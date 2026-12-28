// SPDX-License-Identifier: GPL-3.0-or-later

//! NDDO SCF driver — restricted (RHF) closed shell and unrestricted (UHF) open shell.
//!
//! Because NDDO assumes an orthonormal AO basis, the working equations are the plain
//! eigenproblem `F C = C ε` (no `S`); overlap enters only the resonance term of `H_core`.
//! The initial density is a **superposition of atomic densities** (`sad_density`) — the
//! exact free-atom density in a minimal valence basis, far better than the bare-core guess —
//! and charge convergence is accelerated with the A-DIIS→CDIIS hybrid on the `[F,P]` commutator.

use crate::basis::Basis;
use crate::constants::{AU_DIPOLE_TO_DEBYE, EV_TO_KCAL};
use crate::error::{Pm3Error, Result};
use crate::fock::add_two_electron;
use crate::hamiltonian::{build_core_limited, CoreHamiltonian};
use crate::linalg::{symmetric_eigen, Matrix};
use crate::math::Vec3;
use crate::params::Pm3Parameters;
use crate::repulsion::core_core_energy;
use crate::scf_engine::{self, Controls, Problem};
use crate::scramble::Scrambler;
use crate::system::Molecule;

/// Choice of SCF reference (restricted vs unrestricted), independent of the
/// spin multiplicity. `Auto` picks RHF for a closed shell and UHF for an open
/// shell; `Rhf`/`Uhf` force the reference even for a singlet (a UHF singlet can
/// break spin symmetry, e.g. stretched bonds or diradicals).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Reference {
    #[default]
    Auto,
    Rhf,
    Uhf,
}

/// SCF charge-convergence accelerator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScfAccelerator {
    /// No extrapolation (plain iteration).
    None,
    /// Pulay CDIIS on the `[F,P]` commutator throughout.
    Cdiis,
    /// **A-DIIS** (Hu & Yang, *J. Chem. Phys.* **132**, 054109 (2010)) while far from
    /// convergence, switching to CDIIS once the commutator error drops below a threshold —
    /// the robust hybrid recommended for hard cases (radicals, small gaps, poor guesses).
    AdiisCdiis,
}

/// Whether to look for the ground state.
///
/// The SCF equations are nonlinear and have more than one solution. Iteration finds *a*
/// stationary point, which can be a saddle or an excited state far above the ground state, above
/// all at symmetric geometries and for open shells, and nothing in the convergence test says so.
///
/// See [`Pm3Result::scf_improvement_ev`] for how to tell whether the search changed the
/// answer on a given molecule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ScfStability {
    /// Keep the first converged solution, whatever it is. [`Pm3Result::stable`] is `None`.
    Off,
    /// Follow a state that is no minimum downhill, and solve open shells and molecules with a
    /// small gap from other starting densities as well. That takes from a few to some hundred
    /// times as long as one SCF run.
    #[default]
    Auto,
    /// Try the other starting densities whatever the gap.
    Always,
}

/// Which density the SCF starts from.
///
/// A converged SCF is a fixed point, and a Fock operator that depends on its own density
/// has more than one. Which one the iteration finds is decided by where it starts, so the
/// guess is part of the answer and not only part of the cost. `Auto` is the default and
/// picks per reference; the named variants exist so a stability search can deliberately
/// start somewhere else and compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ScfGuess {
    /// SAD, for both references.
    ///
    /// The unrestricted path used to start from core-Hamiltonian orbitals instead, on the
    /// reasoning that filling one orbital set to two different depths breaks spin symmetry
    /// without fractionally depleting every atom the way a scaled SAD guess does. The
    /// 161-molecule oracle says the reasoning did not survive contact: from the core guess
    /// the O₂ triplet and the amino radical converge to excited solutions (135 and 37
    /// kcal/mol high) and the methoxy radical needs about 1600 iterations, while from SAD
    /// all three land on MOPAC's answer in a few dozen.
    #[default]
    Auto,
    /// Superposition of Atomic Densities: each atom's spherically-averaged neutral valence
    /// configuration, which in a minimal valence basis is the exact free-atom density.
    Sad,
    /// Eigenvectors of the bare core Hamiltonian, filled by aufbau. Ignores electron
    /// repulsion entirely, so it starts from a very different (over-delocalized) density
    /// than SAD and reaches a different basin on molecules where the two exist.
    Core,
    /// SAD with the occupied/virtual balance on the most polarizable atom perturbed, to
    /// break a spatial symmetry the other two guesses preserve. The perturbation is
    /// deterministic; it decays to nothing as the SCF converges, so the fixed point it
    /// reaches is a fixed point of the true Fock.
    SymmetryBroken,
}

#[derive(Clone, Debug)]
pub struct Pm3Options {
    pub charge: f64,
    pub multiplicity: usize,
    pub max_scf: usize,
    pub e_tol: f64,
    pub p_tol: f64,
    /// Legacy flag: `false` forces [`ScfAccelerator::None`] regardless of `accelerator`.
    pub use_diis: bool,
    pub accelerator: ScfAccelerator,
    /// Commutator-error norm below which the ADIIS→CDIIS hybrid switches to CDIIS.
    pub adiis_switch: f64,
    /// Restricted/unrestricted reference. `Auto` (default) uses RHF for closed
    /// shells and UHF for open shells; `Uhf` forces the unrestricted path even
    /// for a singlet.
    pub reference: Reference,
    /// Which density the iteration starts from. The SCF equations have more than one
    /// solution and the guess decides which one is reached, so this is not a mere
    /// efficiency knob: see [`ScfGuess`].
    pub guess: ScfGuess,
    /// Whether to verify that the converged solution is the lowest one reachable, by
    /// re-solving from other starting points. See [`ScfStability`].
    pub stability: ScfStability,
    /// PM3 method variant: which post-SCF corrections (D3/H4/X) to add.
    pub variant: crate::corrections::Variant,
    /// MOPAC's `MMOK` molecular-mechanics correction to the amide torsion.
    ///
    /// **Off by default, and MOPAC's default is on.** It is not part of the PM3
    /// Hamiltonian — a classical `K·sin²(O=C–N–H)` term added to the heat of formation
    /// afterwards — so leaving it off is what makes a pm3-rs number comparable to a
    /// published PM3 one, and a MOPAC run comparable needs `NOMM`. Turn it on to reproduce
    /// a MOPAC default run on a peptide or amide. See
    /// [`crate::corrections::mmok`] for the form, the constant, and how both were measured.
    pub mmok: bool,
    /// Level shift (eV) applied to the virtual space during diagonalization
    /// (Saunders–Hillier). It changes the SCF path/basin without changing the
    /// converged fixed point, preventing the variational collapse to
    /// unphysical charge-transfer states seen for open-shell transition metals.
    pub level_shift_ev: f64,
    /// Density damping factor `λ ∈ [0,1)`: the density fed to the next Fock is
    /// `(1−λ)·P_new + λ·P_old`. Slows early-iteration charge sloshing, which —
    /// together with the level shift — keeps the SCF in the physical basin.
    pub damping: f64,
    /// Optional CPHF/Hessian interaction cutoff radius `r_off` (Bohr). When set,
    /// the coupled-perturbed response damps atom-pair contributions smoothly to
    /// zero between `r_off − 2` and `r_off` (a C² quintic switch), so distant
    /// pairs — whose response is negligible — are skipped. `None` (the default)
    /// computes the exact response and is **bit-identical** to the uncut result.
    pub hessian_cutoff: Option<f64>,
    /// Iteration cap for the coupled-perturbed (CPHF) response behind an analytic Hessian,
    /// infrared intensity, Born charge or Γ-point phonon calculation.
    ///
    /// Was a pair of hard-coded `400`s — one molecular, one periodic — which is a fine default
    /// and a poor ceiling: a stiff response reports "did not converge" and the only remedy was to
    /// edit the crate. Raising it is the first thing to try when a Hessian fails with a large
    /// residual and the SCF underneath it converged cleanly.
    ///
    /// The DFPT path at finite `q` has its own cap, [`crate::DfptOptions::max_iter`], because it
    /// is a different solver with a different convergence problem.
    pub cphf_max_iter: usize,
    /// Soft memory budget (MiB) for Hessian workspaces. It bounds concurrent
    /// finite-difference jobs and CPHF response batches, and rejects an analytic
    /// Hessian before allocation if its resident occupied-virtual blocks alone
    /// exceed the limit. Set to `0` to disable the guard.
    pub hessian_memory_mb: usize,
    /// Soft memory budget (MiB) for the resident `O(N²)` two-electron pair
    /// cache built by [`crate::hamiltonian::build_core_limited`]. Exceeding it
    /// raises [`Pm3Error::ResourceLimit`] before the allocation is attempted,
    /// instead of letting the allocator abort the process. `0` disables the
    /// check. Overridden per-process by `PM3_MAX_PAIR_CACHE_MB`.
    pub integral_memory_mb: usize,
    /// Soft memory budget (MiB) for the SCF convergence-accelerator history.
    /// Each retained iterate costs `O(nao²)`; the effective DIIS depth is
    /// reduced (never below 2) so the history fits. `0` disables the cap and
    /// always keeps the full depth. This is the difference between a
    /// 4800-basis-function job needing 4.4 GiB of history and 0.5 GiB.
    pub scf_memory_mb: usize,
    /// Uniform external electric field (eV per Bohr per elementary charge), or `None` for no
    /// field. **Molecular only** — a uniform field is not compatible with periodic boundary
    /// conditions, and the periodic entry points refuse it rather than ignoring it.
    ///
    /// Referenced to the **coordinate origin**, not to the centre of mass: see
    /// [`crate::dipole`]. For a system with a net charge that makes the energy depend on where
    /// the molecule sits, which is physics rather than a convention — and it means such a system
    /// has no energy minimum in a field, since the field can always pull it further.
    pub field: Option<crate::math::Vec3>,
}

impl Default for Pm3Options {
    fn default() -> Self {
        Self {
            charge: 0.0,
            multiplicity: 1,
            max_scf: 200,
            e_tol: 1.0e-8,
            p_tol: 1.0e-7,
            use_diis: true,
            accelerator: ScfAccelerator::AdiisCdiis,
            adiis_switch: 0.1,
            reference: Reference::Auto,
            guess: ScfGuess::Auto,
            stability: ScfStability::Auto,
            variant: crate::corrections::Variant::Pm3,
            mmok: false,
            level_shift_ev: 0.0,
            damping: 0.0,
            hessian_cutoff: None,
            cphf_max_iter: crate::hessian::CPHF_ITERATIONS,
            hessian_memory_mb: 1024,
            integral_memory_mb: 0,
            scf_memory_mb: 512,
            field: None,
        }
    }
}

/// Resolve the two-electron pair-cache ceiling: the explicit option when set,
/// otherwise the process default (`PM3_MAX_PAIR_CACHE_MB`, else 4 GiB).
pub(crate) fn pair_cache_limit(options: &Pm3Options) -> usize {
    if options.integral_memory_mb > 0 {
        options.integral_memory_mb
    } else {
        crate::hamiltonian::default_pair_cache_limit_mb()
    }
}

/// Deepest convergence-accelerator history the SCF will keep.
const MAX_DIIS_DEPTH: usize = 8;

/// Effective DIIS depth under the configured memory budget.
///
/// A depth-`k` history holds `k` Fock matrices, `k` error matrices and (for
/// A-DIIS) `k` densities — `3 k nao²` doubles. At `nao = 4800` the full depth
/// is 4.4 GiB, which is an out-of-memory abort on most machines; trimming the
/// depth costs a few extra iterations instead. Never drops below 2, the
/// minimum for any extrapolation.
pub(crate) fn diis_depth(nao: usize, matrices_per_slot: usize, budget_mb: usize) -> usize {
    if budget_mb == 0 {
        return MAX_DIIS_DEPTH;
    }
    let per_slot = slot_bytes(nao, matrices_per_slot);
    if per_slot == 0 {
        return MAX_DIIS_DEPTH;
    }
    let budget = budget_mb.saturating_mul(1024 * 1024);
    (budget / per_slot).clamp(2, MAX_DIIS_DEPTH)
}

fn slot_bytes(nao: usize, matrices_per_slot: usize) -> usize {
    matrices_per_slot
        .saturating_mul(nao)
        .saturating_mul(nao)
        .saturating_mul(std::mem::size_of::<f64>())
}

/// Whether the minimum useful history (depth 2) fits the budget.
pub(crate) fn diis_depth_fits(nao: usize, matrices_per_slot: usize, budget_mb: usize) -> bool {
    budget_mb == 0
        || slot_bytes(nao, matrices_per_slot).saturating_mul(2)
            <= budget_mb.saturating_mul(1024 * 1024)
}

#[derive(Clone, Debug)]
pub struct Pm3Result {
    pub density: Matrix,
    /// Spin density `P_α − P_β` (open-shell UHF only; `None` for RHF).
    pub spin_density: Option<Matrix>,
    pub mo_energies: Vec<f64>,
    pub mo_coeff: Matrix,
    pub n_occ: usize,
    /// The β orbital energies and coefficients, and the β occupation count.
    ///
    /// `None` for a restricted run — not "not computed", but "there is one set of orbitals and
    /// [`Pm3Result::mo_coeff`] is it, doubly occupied up to [`Pm3Result::n_occ`]". An
    /// unrestricted run has two genuinely different sets, and both are needed to write a
    /// wavefunction out or to take an open-shell orbital response.
    pub mo_energies_beta: Option<Vec<f64>>,
    pub mo_coeff_beta: Option<Matrix>,
    /// Occupied β count. Equal to `n_occ` for a restricted run.
    pub n_beta: usize,
    pub electronic_ev: f64,
    pub core_ev: f64,
    pub total_ev: f64,
    pub heat_of_formation_kcal: f64,
    pub charges: Vec<f64>,
    pub dipole_debye: Vec3,
    pub dipole_magnitude: f64,
    pub homo_ev: Option<f64>,
    pub lumo_ev: Option<f64>,
    pub iterations: usize,
    /// Always `true`, and kept because a reader should not have to know that to trust the
    /// result: a run that does **not** converge returns
    /// [`crate::error::Pm3Error::ScfNotConverged`] rather than a `Pm3Result` with this set to
    /// `false`. There is no path that produces an unconverged result here. `iterations` beside
    /// it is the number that actually varies.
    pub converged: bool,
    /// True when the UHF (open-shell) path was used.
    pub unrestricted: bool,
    /// How many distinct SCF paths were solved. `1` unless the stability search ran; see
    /// [`ScfStability`].
    pub scf_paths_tried: usize,
    /// How much lower (eV) the returned solution is than the one the default path found
    /// first. Non-zero means the SCF had converged to an excited solution and the search
    /// caught it — worth logging, because it says the default path was not enough for this
    /// molecule.
    pub scf_improvement_ev: f64,
    /// Whether the state is a minimum of the energy within its reference: `Some(false)` if the
    /// energy still falls along some rotation of the orbitals, `None` if that was not checked
    /// ([`ScfStability::Off`]). A minimum need not be the lowest one.
    pub stable: Option<bool>,
}

pub struct Pm3Calculator {
    pub params: Pm3Parameters,
    pub options: Pm3Options,
}

impl Pm3Calculator {
    pub fn new(params: Pm3Parameters) -> Self {
        Self {
            params,
            options: Pm3Options::default(),
        }
    }
    pub fn with_options(params: Pm3Parameters, options: Pm3Options) -> Self {
        Self { params, options }
    }
    pub fn calculate(&self, molecule: &Molecule) -> Result<Pm3Result> {
        run_pm3(molecule, &self.params, &self.options)
    }
}

struct ScfState {
    density: Matrix,
    spin_density: Option<Matrix>,
    mo_energies: Vec<f64>,
    mo_coeff: Matrix,
    n_occ: usize,
    /// The β set, when the two spins have different orbitals. `None` for a restricted run,
    /// where there is one set and `mo_coeff` is it — not "not computed".
    mo_energies_beta: Option<Vec<f64>>,
    mo_coeff_beta: Option<Matrix>,
    n_beta: usize,
    electronic_ev: f64,
    converged: bool,
    /// How far the worst convergence criterion was from its own tolerance, as a ratio.
    error: f64,
    iterations: usize,
    unrestricted: bool,
    stable: Option<bool>,
    paths_tried: usize,
    improvement_ev: f64,
}

/// Enable faer's multi-threaded (rayon) parallelism once per process. faer 0.24
/// defaults to sequential, leaving the O(N³) matmul/eigendecomposition in the
/// SCF single-threaded; on a many-core machine this is the single biggest
/// large-system speedup.
fn enable_faer_parallelism() {
    use std::sync::Once;
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        faer::set_global_parallelism(faer::Par::rayon(0));
    });
}

pub fn run_pm3(
    molecule: &Molecule,
    params: &Pm3Parameters,
    options: &Pm3Options,
) -> Result<Pm3Result> {
    run_pm3_near(molecule, params, options, None)
}

/// [`run_pm3`] at a geometry close to that of `near`, whose electronic state it follows: what a
/// finite difference has to do, where another state would end up in the derivative.
pub(crate) fn run_pm3_near(
    molecule: &Molecule,
    params: &Pm3Parameters,
    options: &Pm3Options,
    near: Option<&Pm3Result>,
) -> Result<Pm3Result> {
    enable_faer_parallelism();
    if molecule.cell.is_some_and(|c| c.n_periodic() > 0) {
        return Err(Pm3Error::InvalidInput(
            "this is a calculation of a molecule, and the structure has a periodic cell; use \
             run_gamma or run_kpoints, or remove the cell"
                .to_string(),
        ));
    }
    let (charge, multiplicity) = charge_and_multiplicity(molecule, options)?;
    check_options(options)?;
    let timing = std::env::var("PM3_TIMING").is_ok();
    let t_all = std::time::Instant::now();
    let basis = Basis::build(molecule, params)?;
    let core = build_core_limited(
        molecule,
        &basis,
        params,
        pair_cache_limit(options),
        options.field,
    )?;
    if timing {
        eprintln!(
            "[timing] basis+core (integrals): {:.3}s  (nao={})",
            t_all.elapsed().as_secs_f64(),
            basis.nao
        );
    }

    let (n_alpha, n_beta) = count_electrons(molecule, params, basis.nao, charge, multiplicity)?;

    // Restricted vs unrestricted: honour an explicit request, else pick by shell.
    let use_uhf = match options.reference {
        Reference::Auto => n_alpha != n_beta,
        Reference::Uhf => true,
        Reference::Rhf => {
            if n_alpha != n_beta {
                return Err(Pm3Error::InvalidInput(format!(
                    "RHF requested for an open-shell system (n_alpha={n_alpha} != n_beta={n_beta}); use UHF or Auto"
                )));
            }
            false
        }
    };
    let counts = if use_uhf {
        vec![n_alpha, n_beta]
    } else {
        vec![n_alpha]
    };
    let state = solve(molecule, &basis, params, &core, counts, options, near)?;
    if timing {
        eprintln!(
            "[timing] SCF ({} iters): {:.3}s",
            state.iterations,
            t_all.elapsed().as_secs_f64()
        );
    }

    // The external field's density-independent half, `−Σ_A Z_A R_A·f`. Its electronic partner
    // `+Tr[P M·f]` is already in `H_core`, and the self-consistent energy counts `H_core` once,
    // so between them the whole of `E_field = −μ·f` is accounted for exactly once.
    let field_nuclear_ev = match options.field {
        Some(f) => crate::dipole::field_terms(molecule, params, &basis, f)?.1,
        None => 0.0,
    };
    let core_ev = core_core_energy(molecule, params)? + field_nuclear_ev;
    let capped_bond_ev = crate::hamiltonian::capped_bond_energy_correction(
        molecule,
        &basis,
        &state.density,
        &core.h_core,
    );
    let electronic_ev = state.electronic_ev + capped_bond_ev;
    // Post-SCF classical corrections (D3/H4/X) per the method variant.
    let correction_ev =
        crate::corrections::correction_energy_with_mmok(molecule, options.variant, options.mmok);
    let total_ev = electronic_ev + core_ev + correction_ev;

    let mut e_isol_sum = 0.0;
    let mut eheat_sum = 0.0;
    for atom in &molecule.atoms {
        let e = params.element(atom.z)?;
        e_isol_sum += e.e_isol;
        eheat_sum += e.eheat_ev;
    }
    let heat_of_formation_kcal = (total_ev - e_isol_sum + eheat_sum) * EV_TO_KCAL;

    if !state.converged {
        return Err(Pm3Error::ScfNotConverged {
            iterations: state.iterations,
            error: state.error,
            diagnosis: None,
        });
    }

    // Mulliken net charges from the total density.
    let mut charges = vec![0.0; molecule.atoms.len()];
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let off = basis.atom_offset[ia];
        let n = basis.atom_norb[ia];
        let mut pop = 0.0;
        for mu in 0..n {
            pop += state.density[(off + mu, off + mu)];
        }
        charges[ia] = params.element(atom.z)?.core_charge - pop;
    }

    // Dipole: the point-charge term plus the s–p hybrid polarization, both in e·Bohr, from the
    // operator in [`crate::dipole`]. It is the same matrix an external field multiplies, and
    // that is the reason it lives there rather than here: `μ = −∂E/∂F` ties the two together,
    // and two separate expressions of one object drift apart silently, each looking right on its
    // own while only their relationship is wrong.
    //
    // The origin is the centre of mass, which is MOPAC's `dipole.F90` convention and matters
    // only for a charged system — `Σ q_i = 0` makes the shift cancel for a neutral one.
    let dipole_origin = crate::dipole::centre_of_mass(molecule, params)?;
    let dip = crate::dipole::dipole_from_density(
        molecule,
        params,
        &basis,
        &state.density,
        dipole_origin,
    )?;
    let dipole_debye = dip * AU_DIPOLE_TO_DEBYE;
    let dipole_magnitude = dipole_debye.norm();

    let nao = basis.nao;
    // Both spin channels, not just α.
    //
    // `mo_energies` is the α spectrum and `n_occ` the α count, so reading the frontier off them
    // alone is right for a closed shell and wrong for an open one: a radical has `n_α > n_β`, so
    // the β LUMO sits below the α LUMO essentially always, and the two HOMOs are separated by
    // whatever the exchange splitting is rather than being equal. The reported gap was the
    // α–α one, which is not the gap.
    //
    // `pbc::kscf::band_edges` has scanned both channels all along; this is the molecular version
    // of the same rule.
    let frontier = |energies: &[f64], occupied: usize| -> (Option<f64>, Option<f64>) {
        (
            (occupied >= 1).then(|| energies[occupied - 1]),
            (occupied < nao).then(|| energies[occupied]),
        )
    };
    let (homo_alpha, lumo_alpha) = frontier(&state.mo_energies, state.n_occ);
    let (homo_beta, lumo_beta) = match &state.mo_energies_beta {
        Some(beta) => frontier(beta, state.n_beta),
        None => (None, None),
    };
    let homo_ev = match (homo_alpha, homo_beta) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (only, None) | (None, only) => only,
    };
    let lumo_ev = match (lumo_alpha, lumo_beta) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (only, None) | (None, only) => only,
    };

    Ok(Pm3Result {
        density: state.density,
        spin_density: state.spin_density,
        mo_energies: state.mo_energies,
        mo_coeff: state.mo_coeff,
        n_occ: state.n_occ,
        mo_energies_beta: state.mo_energies_beta,
        mo_coeff_beta: state.mo_coeff_beta,
        n_beta: state.n_beta,
        electronic_ev,
        core_ev,
        total_ev,
        heat_of_formation_kcal,
        scf_paths_tried: state.paths_tried,
        scf_improvement_ev: state.improvement_ev,
        stable: state.stable,
        charges,
        dipole_debye,
        dipole_magnitude,
        homo_ev,
        lumo_ev,
        iterations: state.iterations,
        converged: state.converged,
        unrestricted: state.unrestricted,
    })
}

/// **Superposition of Atomic Densities (SAD)** initial guess: a block-diagonal density built
/// from each atom's spherically-averaged neutral valence configuration `s^{min(2,Zv)} p^{…}`.
/// In a minimal valence NDDO basis a free atom's density *is* diagonal (spherical symmetry), so
/// this superposition is the exact isolated-atom density and a far better SCF start than the
/// bare core (zero-density) guess — fewer iterations, more robust for larger systems.
fn sad_density(molecule: &Molecule, basis: &Basis, params: &Pm3Parameters) -> Result<Matrix> {
    let nao = basis.nao;
    let mut p = Matrix::zeros(nao, nao);
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let elem = params.element(atom.z)?;
        let off = basis.atom_offset[ia];
        let n = basis.atom_norb[ia];
        if n == 0 {
            continue;
        }
        // MOPAC initial shell occupancies (ios/iop/iod), spherically averaged.
        p[(off, off)] = elem.occ_s;
        if n >= 4 {
            let per_p = elem.occ_p / 3.0;
            for k in 1..4 {
                p[(off + k, off + k)] = per_p;
            }
        }
        if n >= 9 {
            let per_d = elem.occ_d / 5.0;
            for k in 4..9 {
                p[(off + k, off + k)] = per_d;
            }
        }
    }
    Ok(p)
}

/// A SAD density with one atom's `s`/`p` balance tilted, to break a spatial symmetry.
///
/// SAD and the core-Hamiltonian guess are both as symmetric as the molecule is, so on a
/// symmetric molecule they can only reach solutions of that symmetry — and when the true
/// ground state is symmetry-broken, neither finds it however long it iterates. Tilting one
/// atom's shell populations removes that constraint.
///
/// The atom chosen is the one with the largest valence-`p` population, and the tilt moves
/// a fifth of an electron from `p_z` into `p_x`. It is a *guess*: the perturbation is not
/// carried into the Fock operator, so whatever fixed point is reached is a fixed point of
/// the true Fock, and the choice of atom is deterministic so a run is reproducible.
fn symmetry_broken_density(
    molecule: &Molecule,
    basis: &Basis,
    params: &Pm3Parameters,
) -> Result<Matrix> {
    let mut p = sad_density(molecule, basis, params)?;
    let mut target = None;
    let mut best = 0.0;
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let elem = params.element(atom.z)?;
        if basis.atom_norb[ia] >= 4 && elem.occ_p > best {
            best = elem.occ_p;
            target = Some(ia);
        }
    }
    if let Some(ia) = target {
        let off = basis.atom_offset[ia];
        let tilt = 0.2_f64.min(p[(off + 3, off + 3)]);
        p[(off + 3, off + 3)] -= tilt;
        p[(off + 1, off + 1)] += tilt;
    }
    Ok(p)
}

/// The ground state for `counts` occupied orbitals per channel (one channel: closed shell), or the
/// minimum next to the state `near`.
fn solve(
    molecule: &Molecule,
    basis: &Basis,
    params: &Pm3Parameters,
    core: &CoreHamiltonian,
    counts: Vec<usize>,
    options: &Pm3Options,
    near: Option<&Pm3Result>,
) -> Result<ScfState> {
    let nao = basis.nao;
    let weight = if counts.len() == 1 { 2.0 } else { 1.0 };
    // A superposition of neutral atoms, scaled to the electrons there are: a cation started with
    // those of the neutral atoms has an energy that A-DIIS never leaves again. It is split by the
    // numbers of the two spins.
    let split = |p: &Matrix| -> Vec<Matrix> {
        let held: f64 = (0..nao).map(|i| p[(i, i)]).sum();
        let even;
        let (p, held) = if held > 0.0 {
            (p, held)
        } else {
            // Every atom gave its electrons away and some came back: spread them evenly.
            even = Matrix::identity(nao);
            (&even, nao.max(1) as f64)
        };
        counts
            .iter()
            .map(|&n| scaled(p, weight * n as f64 / held))
            .collect()
    };
    let guess = match options.guess {
        ScfGuess::Auto | ScfGuess::Sad => split(&sad_density(molecule, basis, params)?),
        ScfGuess::SymmetryBroken => split(&symmetry_broken_density(molecule, basis, params)?),
        ScfGuess::Core => {
            let (_, c) = symmetric_eigen(&core.h_core)?;
            let filled = |&n: &usize| density_from_coeff(&c, n, weight);
            counts.iter().map(filled).collect()
        }
    };
    let total = |p: &[Matrix]| match p {
        [a, b] => sum(a, b, 1.0),
        _ => p[0].clone(),
    };
    let two_electron = |p: &[Matrix], h_core: Option<&Matrix>| -> Result<Vec<Matrix>> {
        let total = total(p);
        let halved;
        let spins = if p.len() == 1 {
            halved = [scaled(&total, 0.5)];
            &halved[..]
        } else {
            p
        };
        spins
            .iter()
            .map(|spin| add_two_electron(molecule, basis, params, core, h_core, &total, spin))
            .collect()
    };
    let scrambler = Scrambler::new(molecule, basis, params);
    let problem = Problem {
        scrambler: &scrambler,
        nao,
        n_occ: counts.clone(),
        weight,
        h_core: &core.h_core,
        fock: &|p| two_electron(p, Some(&core.h_core)),
        response: &|p| two_electron(p, None),
        energy_offset: &|_| Ok(0.0),
        crystal: false,
    };
    let controls = controls(options, nao, counts.len());
    let near = near.map(|s| match &s.spin_density {
        Some(spin) if counts.len() == 2 => vec![
            scaled(&sum(&s.density, spin, 1.0), 0.5),
            scaled(&sum(&s.density, spin, -1.0), 0.5),
        ],
        _ if counts.len() == 2 => vec![scaled(&s.density, 0.5); 2],
        _ => vec![s.density.clone()],
    });
    let mut s = scf_engine::solve_near(&problem, near, guess, &controls)?;
    let density = total(&s.densities);
    let open = counts.len() == 2;
    let spin_density = open.then(|| sum(&s.densities[0], &s.densities[1], -1.0));
    let (mo_energies_beta, mo_coeff_beta) = if open {
        (Some(s.energies.remove(1)), Some(s.coeff.remove(1)))
    } else {
        (None, None)
    };
    Ok(ScfState {
        density,
        spin_density,
        mo_energies: s.energies.remove(0),
        mo_coeff: s.coeff.remove(0),
        n_occ: counts[0],
        mo_energies_beta,
        mo_coeff_beta,
        n_beta: counts[counts.len() - 1],
        electronic_ev: s.energy,
        converged: s.converged,
        error: s.ratio,
        iterations: s.iterations,
        unrestricted: open,
        stable: s.stable,
        paths_tried: s.starts,
        improvement_ev: s.first.map_or(0.0, |e| (e - s.energy).max(0.0)),
    })
}

/// What the engine is told by the options.
pub(crate) fn controls(options: &Pm3Options, nao: usize, channels: usize) -> Controls {
    let accelerator = if options.use_diis {
        options.accelerator
    } else {
        ScfAccelerator::None
    };
    // A-DIIS keeps densities beside the Fock and error matrices. Where the budget holds not even
    // two passes of that, CDIIS does without them.
    let slot = |matrices: usize| matrices * channels;
    let accelerator = match accelerator {
        ScfAccelerator::AdiisCdiis if !diis_depth_fits(nao, slot(3), options.scf_memory_mb) => {
            ScfAccelerator::Cdiis
        }
        other => other,
    };
    let kept = if accelerator == ScfAccelerator::AdiisCdiis {
        3
    } else {
        2
    };
    Controls {
        max_iter: options.max_scf,
        e_tol: options.e_tol,
        p_tol: options.p_tol,
        accelerator,
        adiis_switch: options.adiis_switch,
        level_shift: options.level_shift_ev,
        damping: options.damping,
        check_stability: options.stability != ScfStability::Off,
        always_search: options.stability == ScfStability::Always,
        history: diis_depth(nao, slot(kept), options.scf_memory_mb),
    }
}

fn scaled(p: &Matrix, factor: f64) -> Matrix {
    let mut out = p.clone();
    out.as_mut_slice().iter_mut().for_each(|v| *v *= factor);
    out
}

/// `a + sign · b`
fn sum(a: &Matrix, b: &Matrix, sign: f64) -> Matrix {
    let mut out = a.clone();
    for (x, y) in out.as_mut_slice().iter_mut().zip(b.as_slice()) {
        *x += sign * y;
    }
    out
}

/// How far the worst of two convergence criteria is from its own tolerance, as a ratio: below 1 is
/// converged. A tolerance that is zero or not finite is no criterion; with neither there is nothing
/// that could say that the iteration has converged.
pub(crate) fn tolerance_ratio(de: f64, e_tol: f64, dp: f64, p_tol: f64) -> f64 {
    let active = |tol: f64| tol.is_finite() && tol > 0.0;
    if !active(e_tol) && !active(p_tol) {
        return f64::INFINITY;
    }
    let one = |value: f64, tol: f64| if active(tol) { value / tol } else { 0.0 };
    one(de, e_tol).max(one(dp, p_tol))
}

/// Build a density `P = w Σ_{k<n_occ} c_k c_kᵀ` from MO coefficients (`w` = 2 for RHF, 1 for UHF).
fn density_from_coeff(c: &Matrix, n_occ: usize, weight: f64) -> Matrix {
    let nao = c.rows;
    if nao == 0 {
        return Matrix::zeros(0, 0);
    }
    if n_occ == 0 {
        return Matrix::zeros(nao, nao);
    }
    // P = weight · C_occ C_occᵀ, directly into the row-major result.
    c.leading_columns_gram(n_occ, weight)
}

/// The α and β electrons of a system with this charge and multiplicity, which have to exist and to fit
/// into `nao` orbitals.
pub(crate) fn count_electrons(
    molecule: &Molecule,
    params: &Pm3Parameters,
    nao: usize,
    charge: f64,
    multiplicity: usize,
) -> Result<(usize, usize)> {
    let mut n_elec = -charge;
    for atom in &molecule.atoms {
        n_elec += params.element(atom.z)?.core_charge;
    }
    let rounded = n_elec.round();
    // Written so that a charge that is not a number fails too.
    let whole = (n_elec - rounded).abs() <= 1.0e-6 && rounded >= 0.0;
    if !whole {
        return Err(Pm3Error::InvalidInput(format!(
            "invalid electron count {n_elec} (total charge {charge})"
        )));
    }
    if rounded > 2.0 * nao as f64 {
        return Err(Pm3Error::InvalidInput(format!(
            "{rounded} electrons do not fit into {nao} orbitals (total charge {charge})"
        )));
    }
    let n = rounded as usize;
    let unpaired = multiplicity.saturating_sub(1);
    if unpaired > n || !(n - unpaired).is_multiple_of(2) {
        return Err(Pm3Error::InvalidInput(format!(
            "electron count {n} is incompatible with multiplicity {multiplicity} (need same parity)"
        )));
    }
    let (n_alpha, n_beta) = ((n + unpaired) / 2, (n - unpaired) / 2);
    if n_alpha > nao {
        return Err(Pm3Error::InvalidInput(format!(
            "multiplicity {multiplicity} puts {n_alpha} alpha electrons into {nao} orbitals"
        )));
    }
    Ok((n_alpha, n_beta))
}

/// The charge and the multiplicity of a calculation: those of the options, or of the molecule where
/// the options leave them at their defaults. Two different settings are an error.
pub(crate) fn charge_and_multiplicity(
    molecule: &Molecule,
    options: &Pm3Options,
) -> Result<(f64, usize)> {
    let charge =
        reconcile_scalar_metadata("charge", molecule.charge, options.charge, 0.0, 1.0e-12)?;
    let multiplicity = reconcile_usize_metadata(
        "multiplicity",
        molecule.multiplicity,
        options.multiplicity,
        1,
    )?;
    if multiplicity < 1 {
        return Err(Pm3Error::InvalidInput(
            "multiplicity must be >= 1".to_string(),
        ));
    }
    check_positions(molecule)?;
    let field = options.field.unwrap_or_else(Vec3::zero);
    if field.to_array().iter().any(|x| !x.is_finite()) {
        return Err(Pm3Error::InvalidInput(
            "a component of the electric field is not a finite number".to_string(),
        ));
    }
    Ok((charge, multiplicity))
}

/// Refuse a coordinate that is no number, and two atoms in one place: without this the SCF fails for
/// no reason that it could name.
fn check_positions(molecule: &Molecule) -> Result<()> {
    let at: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    if let Some(i) = at
        .iter()
        .position(|r| r.to_array().iter().any(|x| !x.is_finite()))
    {
        return Err(Pm3Error::InvalidInput(format!(
            "a coordinate of atom {} is not a finite number",
            i + 1
        )));
    }
    let cell = molecule.cell.filter(|c| c.n_periodic() > 0);
    let apart = |d: Vec3| match cell {
        Some(cell) => {
            let f = cell.to_fractional(d).unwrap_or(d).to_array();
            // Images in one place are a whole number of lattice vectors apart.
            let part = [0, 1, 2].map(|k| f[k] - if cell.pbc[k] { f[k].round() } else { 0.0 });
            cell.to_cartesian(Vec3::new(part[0], part[1], part[2]))
                .norm()
        }
        None => d.norm(),
    };
    for (i, a) in at.iter().enumerate() {
        if let Some(j) = at[..i].iter().position(|b| apart(*a - *b) < COINCIDENT) {
            return Err(Pm3Error::InvalidInput(format!(
                "atoms {} and {} are in the same place",
                j + 1,
                i + 1
            )));
        }
    }
    Ok(())
}

/// Two atoms closer than this (Bohr) are in one place.
const COINCIDENT: f64 = 1.0e-3;

/// Settings that no iteration could make sense of.
pub(crate) fn check_options(options: &Pm3Options) -> Result<()> {
    let refuse = |what: String| Err(Pm3Error::InvalidInput(what));
    if !(0.0..1.0).contains(&options.damping) {
        return refuse(format!(
            "damping must be in [0, 1), not {}",
            options.damping
        ));
    }
    if !options.level_shift_ev.is_finite() {
        return refuse(format!("the level shift is {} eV", options.level_shift_ev));
    }
    if options.max_scf == 0 {
        return refuse("max_scf must be at least 1".to_string());
    }
    Ok(())
}

fn reconcile_scalar_metadata(
    name: &str,
    molecule_value: f64,
    option_value: f64,
    default: f64,
    tolerance: f64,
) -> Result<f64> {
    let molecule_set = (molecule_value - default).abs() > tolerance;
    let option_set = (option_value - default).abs() > tolerance;
    if molecule_set && option_set && (molecule_value - option_value).abs() > tolerance {
        return Err(Pm3Error::InvalidInput(format!(
            "conflicting {name}: molecule={molecule_value}, options={option_value}"
        )));
    }
    Ok(if option_set {
        option_value
    } else {
        molecule_value
    })
}

fn reconcile_usize_metadata(
    name: &str,
    molecule_value: usize,
    option_value: usize,
    default: usize,
) -> Result<usize> {
    let molecule_set = molecule_value != default;
    let option_set = option_value != default;
    if molecule_set && option_set && molecule_value != option_value {
        return Err(Pm3Error::InvalidInput(format!(
            "conflicting {name}: molecule={molecule_value}, options={option_value}"
        )));
    }
    Ok(if option_set {
        option_value
    } else {
        molecule_value
    })
}

/// Solve the Pulay DIIS coefficient system from a precomputed `⟨E_i,E_j⟩` Gram matrix.
pub(crate) fn diis_coeffs_from_gram(gram: &[Vec<f64>]) -> Option<Vec<f64>> {
    let n = gram.len();
    if n < 2 {
        return None;
    }
    // Normalize the Gram block before solving. The coefficients are invariant under
    // `B → B/s` (only the Lagrange multiplier scales), but the pivot test in
    // [`solve_bordered_small`] is an *absolute* threshold, and `⟨E_i,E_j⟩ ~ ‖E‖²` shrinks
    // quadratically as the SCF converges. Without this, a run whose error reaches ~1e-5
    // hands the solver a matrix whose entries are all ~1e-10 and gets either a spurious
    // `None` or wildly amplified coefficients — which shows up as DIIS converging nicely
    // and then walking back out into a limit cycle.
    let scale = gram
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let dim = n + 1;
    let mut b = Matrix::zeros(dim, dim);
    for i in 0..n {
        for j in 0..n {
            b[(i, j)] = gram[i][j] / scale;
        }
        b[(i, n)] = -1.0;
        b[(n, i)] = -1.0;
    }
    let mut rhs = vec![0.0; dim];
    rhs[n] = -1.0;
    // The DIIS matrix (a small bordered saddle-point system) becomes singular near
    // convergence when the error vectors turn linearly dependent. A pivot-guarded
    // Gaussian elimination returns `None` there so the caller falls back to the plain
    // Fock — faer's LU instead returns a degenerate solution that derails DIIS. The heavy
    // O(n^3) eigendecomposition still uses faer; only this tiny solve is bespoke.
    crate::scf_engine::solve_bordered_small(&b, &rhs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(xyz: &str, charge: f64) -> Pm3Result {
        let mol = Molecule::from_xyz_str(xyz, charge).unwrap();
        let params = Pm3Parameters::standard().unwrap();
        run_pm3(&mol, &params, &Pm3Options::default()).unwrap()
    }

    /// The reported frontier is the frontier of **both** spin channels.
    ///
    /// `mo_energies` is the α spectrum and `n_occ` the α count, so reading HOMO and LUMO off
    /// them alone gives the α–α gap, which for an open shell is not the gap: a radical has
    /// `n_α > n_β`, so its β LUMO lies below its α LUMO. The number was surfaced all the way to
    /// `pm3_rs.single_point()["lumo_ev"]`.
    #[test]
    fn the_open_shell_frontier_reads_both_spins() {
        const METHYL: &str = "4\nmethyl\nC 0.0 0.0 0.0\nH 1.0787 0.0 0.0\n\
                              H -0.5393 0.9341 0.0\nH -0.5393 -0.9341 0.0\n";
        let result = run_mult(METHYL, 0.0, 2);
        assert!(result.unrestricted, "a doublet takes the unrestricted path");

        let beta = result
            .mo_energies_beta
            .as_ref()
            .expect("an unrestricted result carries the beta spectrum");
        let alpha_lumo = result.mo_energies[result.n_occ];
        let beta_lumo = beta[result.n_beta];

        // Non-vacuity: the two channels really do disagree here, so the test can tell the
        // both-spin rule from the alpha-only one.
        assert!(
            (alpha_lumo - beta_lumo).abs() > 1.0e-3,
            "the two LUMOs agree to {:.3e}; this system cannot distinguish the two rules",
            (alpha_lumo - beta_lumo).abs()
        );
        assert!(
            beta_lumo < alpha_lumo,
            "a radical's singly occupied level leaves the beta LUMO below the alpha one"
        );

        let lumo = result.lumo_ev.expect("a frontier exists");
        assert!(
            (lumo - beta_lumo).abs() < 1.0e-12,
            "the reported LUMO is {lumo}, the alpha-only answer; the real one is {beta_lumo}"
        );
        let homo = result.homo_ev.expect("a frontier exists");
        let expected_homo = result.mo_energies[result.n_occ - 1].max(beta[result.n_beta - 1]);
        assert!((homo - expected_homo).abs() < 1.0e-12);
        assert!(homo <= lumo, "the gap came out negative: {homo} to {lumo}");
    }

    fn run_mult(xyz: &str, charge: f64, mult: usize) -> Pm3Result {
        let mol = Molecule::from_xyz_str(xyz, charge).unwrap();
        let params = Pm3Parameters::standard().unwrap();
        let opts = Pm3Options {
            charge,
            multiplicity: mult,
            ..Pm3Options::default()
        };
        run_pm3(&mol, &params, &opts).unwrap()
    }

    #[test]
    fn diis_depth_respects_the_memory_budget() {
        // Unlimited budget keeps the full depth.
        assert_eq!(diis_depth(1800, 3, 0), MAX_DIIS_DEPTH);
        // 512 MiB / (3 · 1800² · 8 B = 74.2 MiB) = 6 slots.
        assert_eq!(diis_depth(1800, 3, 512), 6);
        // A huge basis is floored at 2 rather than 0.
        assert_eq!(diis_depth(8000, 3, 512), 2);
        // ...and at that size a depth-2 A-DIIS history does not fit, so the
        // caller degrades to CDIIS instead of blowing the budget.
        assert!(!diis_depth_fits(8000, 3, 512));
        assert!(diis_depth_fits(1800, 3, 512));
        // A small system is unaffected.
        assert_eq!(diis_depth(60, 3, 512), MAX_DIIS_DEPTH);
    }

    #[test]
    fn scf_memory_budget_does_not_change_the_converged_energy() {
        // Trimming the accelerator history is a path change only: the SCF fixed
        // point (and hence every reported quantity) must be identical.
        let xyz =
            "4\nformaldehyde\nC 0.0 0.0 0.0\nO 0.0 0.0 1.21\nH 0.94 0.0 -0.54\nH -0.94 0.0 -0.54\n";
        let molecule = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let params = Pm3Parameters::standard().unwrap();
        let full = run_pm3(&molecule, &params, &Pm3Options::default()).unwrap();
        // 1 MiB forces the minimum depth and the A-DIIS → CDIIS degradation.
        let tight = run_pm3(
            &molecule,
            &params,
            &Pm3Options {
                scf_memory_mb: 1,
                ..Pm3Options::default()
            },
        )
        .unwrap();
        assert!(tight.converged);
        assert!(
            (full.total_ev - tight.total_ev).abs() < 1.0e-8,
            "full={} tight={}",
            full.total_ev,
            tight.total_ev
        );
    }

    #[test]
    fn pair_cache_budget_is_reported_not_aborted() {
        // 180 atoms → 16 110 pairs → ~3 MiB of pair cache.
        let mut xyz = String::from("180\nwater lattice\n");
        for i in 0..60 {
            let (x, y, z) = (
                3.1 * (i % 5) as f64,
                3.1 * ((i / 5) % 4) as f64,
                3.1 * (i / 20) as f64,
            );
            xyz.push_str(&format!(
                "O {x} {y} {z}\nH {} {y} {z}\nH {} {} {z}\n",
                x + 0.96,
                x - 0.24,
                y + 0.93
            ));
        }
        let molecule = Molecule::from_xyz_str(&xyz, 0.0).unwrap();
        let params = Pm3Parameters::standard().unwrap();
        let basis = Basis::build(&molecule, &params).unwrap();
        let required = crate::hamiltonian::pair_cache_bytes(&basis);
        assert!(required > 2 * 1024 * 1024, "cache estimate {required} B");

        // A budget below the requirement must fail cleanly, before allocating.
        let err = match crate::hamiltonian::build_core_limited(&molecule, &basis, &params, 1, None)
        {
            Err(err) => err,
            Ok(_) => panic!("a 1 MiB budget must reject a 3 MiB pair cache"),
        };
        let message = err.to_string();
        assert!(
            matches!(err, Pm3Error::ResourceLimit { .. }) && message.contains("pair cache"),
            "unexpected error: {message}"
        );
        // Zero disables the check; a large budget passes.
        assert!(
            crate::hamiltonian::build_core_limited(&molecule, &basis, &params, 0, None).is_ok()
        );
        assert!(
            crate::hamiltonian::build_core_limited(&molecule, &basis, &params, 4096, None).is_ok()
        );
    }

    #[test]
    fn molecule_charge_and_multiplicity_are_honored() {
        let xyz = "2\nh2+\nH 0.0 0.0 0.0\nH 0.74 0.0 0.0\n";
        let params = Pm3Parameters::standard().unwrap();
        let molecule_metadata = Molecule::from_xyz_str(xyz, 1.0)
            .unwrap()
            .with_multiplicity(2);
        let from_molecule = run_pm3(&molecule_metadata, &params, &Pm3Options::default()).unwrap();

        let neutral_metadata = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let explicit = run_pm3(
            &neutral_metadata,
            &params,
            &Pm3Options {
                charge: 1.0,
                multiplicity: 2,
                ..Pm3Options::default()
            },
        )
        .unwrap();
        assert!(from_molecule.unrestricted);
        assert!((from_molecule.total_ev - explicit.total_ev).abs() < 1.0e-12);
        assert!((from_molecule.charges.iter().sum::<f64>() - 1.0).abs() < 1.0e-10);
    }

    #[test]
    fn conflicting_molecule_and_option_metadata_is_rejected() {
        let xyz = "2\nh2\nH 0.0 0.0 0.0\nH 0.74 0.0 0.0\n";
        let molecule = Molecule::from_xyz_str(xyz, 1.0).unwrap();
        let params = Pm3Parameters::standard().unwrap();
        let err = run_pm3(
            &molecule,
            &params,
            &Pm3Options {
                charge: -1.0,
                multiplicity: 1,
                ..Pm3Options::default()
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("conflicting charge"));
    }

    #[test]
    fn water_heat_of_formation() {
        let xyz =
            "3\nwater\nO 0.0000 0.0000 0.0000\nH 0.9584 0.0000 0.0000\nH -0.2400 0.9278 0.0000\n";
        let r = run(xyz, 0.0);
        eprintln!(
            "H2O: dHf={:.3} kcal/mol  elec={:.4} eV core={:.4} eV  dipole={:.3} D  charges={:?}  iters={}",
            r.heat_of_formation_kcal, r.electronic_ev, r.core_ev, r.dipole_magnitude, r.charges, r.iterations
        );
        assert!(r.converged);
        // MOPAC v23.2.5, PM3 1SCF, same geometry: -53.2301514568744 kcal/mol
        // and 1.762063533710513 D (see tools/oracle/PM3_VALIDATION.md).
        assert!((r.heat_of_formation_kcal - (-53.2301514568744)).abs() < 0.005);
        assert!((r.dipole_magnitude - 1.762063533710513).abs() < 0.002);
        let qsum: f64 = r.charges.iter().sum();
        assert!(qsum.abs() < 1e-6);
        assert!(r.charges[0] < 0.0 && r.charges[1] > 0.0);
    }

    #[test]
    fn water_no_diis_debug() {
        let xyz =
            "3\nwater\nO 0.0000 0.0000 0.0000\nH 0.9584 0.0000 0.0000\nH -0.2400 0.9278 0.0000\n";
        let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let params = Pm3Parameters::standard().unwrap();
        let opts = Pm3Options {
            use_diis: false,
            max_scf: 500,
            ..Pm3Options::default()
        };
        let r = run_pm3(&mol, &params, &opts).unwrap();
        eprintln!(
            "H2O(no-diis): dHf={:.3} conv={} iters={}",
            r.heat_of_formation_kcal, r.converged, r.iterations
        );
    }

    #[test]
    fn methane_heat_of_formation() {
        let xyz = "5\nmethane\nC 0.0000 0.0000 0.0000\nH 0.6276 0.6276 0.6276\nH -0.6276 -0.6276 0.6276\nH -0.6276 0.6276 -0.6276\nH 0.6276 -0.6276 -0.6276\n";
        let r = run(xyz, 0.0);
        eprintln!(
            "CH4: dHf={:.3} kcal/mol dipole={:.3} D iters={}",
            r.heat_of_formation_kcal, r.dipole_magnitude, r.iterations
        );
        assert!(r.converged);
    }

    #[test]
    fn accelerators_agree_on_energy() {
        // A-DIIS→CDIIS, plain CDIIS, and no acceleration must reach the same converged
        // energy (same SCF fixed point); the hybrid should not need more iterations.
        let xyz =
            "4\nformaldehyde\nC 0.0 0.0 0.0\nO 0.0 0.0 1.21\nH 0.94 0.0 -0.54\nH -0.94 0.0 -0.54\n";
        let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let params = Pm3Parameters::standard().unwrap();
        let run = |acc: ScfAccelerator| {
            let opts = Pm3Options {
                accelerator: acc,
                ..Pm3Options::default()
            };
            run_pm3(&mol, &params, &opts).unwrap()
        };
        let hybrid = run(ScfAccelerator::AdiisCdiis);
        let cdiis = run(ScfAccelerator::Cdiis);
        let none = run(ScfAccelerator::None);
        eprintln!(
            "iters: hybrid={} cdiis={} none={}  E(hybrid)={:.6}",
            hybrid.iterations, cdiis.iterations, none.iterations, hybrid.total_ev
        );
        assert!((hybrid.total_ev - cdiis.total_ev).abs() < 1e-6);
        assert!((hybrid.total_ev - none.total_ev).abs() < 1e-6);
        // Both accelerated paths should be far faster than plain iteration.
        assert!(hybrid.iterations < none.iterations);
    }

    #[test]
    fn methyl_radical_uhf() {
        // Planar CH3 radical (doublet): UHF must converge, be open-shell, and carry net spin.
        let xyz = "4\nmethyl\nC 0.0 0.0 0.0\nH 1.079 0.0 0.0\nH -0.5395 0.9344 0.0\nH -0.5395 -0.9344 0.0\n";
        let r = run_mult(xyz, 0.0, 2);
        eprintln!(
            "CH3.: dHf={:.3} kcal/mol unrestricted={} iters={}",
            r.heat_of_formation_kcal, r.unrestricted, r.iterations
        );
        assert!(r.converged);
        assert!(r.unrestricted);
        // Total spin population (∫ P_α − P_β) should be ≈ 1 unpaired electron.
        let spin = r.spin_density.as_ref().unwrap();
        let n_spin: f64 = (0..spin.rows).map(|i| spin[(i, i)]).sum();
        assert!((n_spin - 1.0).abs() < 1e-6, "net spin {n_spin}");
        // Frozen regression value at this geometry (r(C-H) = 1.079 Å). The
        // MOPAC v23.2.5 UHF/DOUBLET oracle comparison for CH3 uses the
        // r = 1.078 Å geometry and lives in `tests/molecules.rs`
        // (28.0055283157567 kcal/mol); see tools/oracle/PM3_VALIDATION.md.
        assert!((r.heat_of_formation_kcal - 28.0222138930039).abs() < 0.005);
    }
}
