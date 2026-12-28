// SPDX-License-Identifier: GPL-3.0-or-later

//! Born effective charges: the dipole a cell acquires per unit displacement of one atom.
//!
//! ```text
//! Z*_{a,αβ} = ∂(Ω P_α) / ∂u_{a,β}
//! ```
//!
//! # What carries the long-range part of a lattice vibration
//!
//! Without them a polar crystal's longitudinal and transverse optical branches stay degenerate
//! as `q → 0`, which is wrong by an amount that is not small. They are the input the
//! non-analytic term of the dynamical matrix is built from — see [`crate::pbc::phonon`] — and
//! they are also the periodic analogue of the molecular atomic polar tensor that
//! [`crate::ir`] contracts for infrared intensities.
//!
//! # The expression, in this model
//!
//! The cell dipole is `Σ_b Q_b R_b + Σ_b μ_b`, with `Q_b` the net atomic charge and `μ_b` the
//! on-site `sp` hybridization moment that the same dipole operator [`crate::dipole`] uses.
//! Differentiating:
//!
//! ```text
//! Z*_{a,αβ} = Q_a δ_αβ  +  Σ_b R_{b,α} ∂Q_b/∂u_{a,β}  +  Σ_b ∂μ_{b,α}/∂u_{a,β}
//! ```
//!
//! The first term is the atom's own charge moving with it. The other two are the electrons
//! rearranging, and both come from the coupled-perturbed response
//! (`pbc::dfpt::phonon_response`) — the same response the Γ-point force constants use.
//!
//! # Why this is well defined under periodic boundary conditions when the polarization is not
//!
//! `Σ_b R_b Q_b` depends on where the cell origin is put, and the polarization of a periodic
//! solid is famously defined only modulo a quantum. The **derivative** is not: charge is
//! conserved, so `Σ_b ∂Q_b/∂u_a = 0`, and the origin dependence cancels term by term. That is
//! what makes this computable here while an absolute polarization is not — and it is *measured*
//! rather than argued, by `tests/pbc_born_charges.rs`, which recomputes with the cell shifted.
//!
//! # The check that matters
//!
//! `Σ_a Z*_a = 0`, the acoustic sum rule for Born charges: translating the whole crystal
//! produces no dipole. It follows from charge conservation and nothing else, so a violation is a
//! bug in the response rather than a physical effect.
//!
//! Note what that check cannot see. An implementation returning only the `Q_a δ_αβ` term — the
//! rigid-ion charges, with no electronic response at all — satisfies it exactly, because the net
//! charges already sum to zero in a neutral cell. The test suite therefore also pins a
//! homonuclear chain, whose true `Z*` is near zero only *because* the response cancels the
//! point-charge term.

// A note on `clippy::needless_range_loop`, allowed below.
//
// The loop variables here are Cartesian directions (`alpha`, `beta`, `axis`), atom indices, or
// the rows and columns of a matrix being eliminated. The index *is* the meaning: `for alpha in
// 0..3` says which direction, where `for (alpha, row) in out.iter_mut().enumerate()` says it
// less clearly and no more safely. Several of these loops also index two different tensors by
// the same direction, which no single iterator expresses.
#![allow(clippy::needless_range_loop)]

use crate::error::Result;
use crate::params::Pm3Parameters;
use crate::pbc::gamma::PeriodicOptions;
use crate::scf::Pm3Options;
use crate::system::Molecule;

/// Born effective charges, one `3 × 3` tensor per atom, in units of the elementary charge.
///
/// Row index is the polarization direction `α`, column index the displacement direction `β`:
/// `tensor[α][β] = ∂(Ω P_α)/∂u_β`.
///
/// # The cost, and the route not taken
///
/// `3N` coupled-perturbed solves, one per degree of freedom, each contracted against the dipole
/// operator. `Z*` is a mixed second derivative, `∂²E/∂𝓔_α ∂u_{aβ}`, so the interchange theorem
/// says the **field** could carry the self-consistency instead — three solves whatever `N` is.
///
/// That was implemented and withdrawn. It gave the wrong tensor, and fixing it was not worth
/// pursuing at the time because the measurement that mattered pointed elsewhere: at the time it
/// was tried, **85% of a Born-charge run was one long-range lattice sum being recomputed `6N`
/// times**, and replacing `3N` solves with three changed the wall clock by nothing at all. With
/// that fixed (see `pbc::dfpt::LongRangeKernels`) the solves are what remains, and the
/// interchange route is worth about another 3x — for whoever wants it, with the warning that its
/// contraction is not as obvious as the theorem makes it sound.
pub fn born_charges(
    molecule: &Molecule,
    params: &Pm3Parameters,
    options: &Pm3Options,
    periodic: &PeriodicOptions,
) -> Result<Vec<[[f64; 3]; 3]>> {
    let response = crate::pbc::dfpt::phonon_response(molecule, params, options, periodic)?;
    let basis = crate::basis::Basis::build(molecule, params)?;
    let nat = molecule.atoms.len();

    // The ground state's net atomic charges, `Q_a = Z_a^core − Σ_{μ∈a} P_μμ`.
    let mut charges = Vec::with_capacity(nat);
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let offset = basis.atom_offset[ia];
        let norb = basis.atom_norb[ia];
        let population: f64 = (0..norb)
            .map(|mu| response.scf.density[(offset + mu, offset + mu)])
            .sum();
        charges.push(params.element(atom.z)?.core_charge - population);
    }

    let mut out = vec![[[0.0_f64; 3]; 3]; nat];
    for a in 0..nat {
        for beta in 0..3 {
            for alpha in 0..3 {
                // The atom's own charge, moving with it, and the electrons that move because of it.
                let own = if alpha == beta { charges[a] } else { 0.0 };
                out[a][alpha][beta] = own + response.dipole[3 * a + beta][alpha];
            }
        }
    }
    Ok(out)
}

/// The largest `|Σ_a Z*_{a,αβ}|` over the nine components — the acoustic sum rule's residual.
///
/// Reported rather than enforced. Translating the whole crystal produces no dipole, so this is
/// zero for an exact response and a measure of the response's own convergence otherwise. A
/// caller who wants the rule imposed can subtract `Σ_a Z*_a / N` from every tensor, but doing it
/// silently would hide exactly the number that says whether the response converged.
pub fn born_charge_sum_rule_residual(born: &[[[f64; 3]; 3]]) -> f64 {
    let mut worst = 0.0_f64;
    for alpha in 0..3 {
        for beta in 0..3 {
            let total: f64 = born.iter().map(|z| z[alpha][beta]).sum();
            worst = worst.max(total.abs());
        }
    }
    worst
}

/// Subtract the mean violation from every tensor, so that `Σ_a Z*_a = 0` exactly.
///
/// The counterpart of [`crate::pbc::hessian::enforce_acoustic_sum_rule`] for the charges, and
/// used for the same reason: the non-analytic term of a dynamical matrix is built from `Z*`, and
/// a residual there leaks into the acoustic branch at small `q` where the two nearly cancel.
/// Check [`born_charge_sum_rule_residual`] *before* calling this — if it is not already small,
/// something is wrong with the response and flattening it hides that.
pub fn enforce_born_sum_rule(born: &mut [[[f64; 3]; 3]]) {
    let nat = born.len();
    if nat == 0 {
        return;
    }
    for alpha in 0..3 {
        for beta in 0..3 {
            let share: f64 = born.iter().map(|z| z[alpha][beta]).sum::<f64>() / nat as f64;
            for z in born.iter_mut() {
                z[alpha][beta] -= share;
            }
        }
    }
}
