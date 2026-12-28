// SPDX-License-Identifier: GPL-3.0-or-later

//! The self-consistency engine shared by the restricted and the unrestricted molecular SCF.
//!
//! An SCF iteration finds *a* stationary point of the energy, and nothing in `F C = C ε` says
//! which one. Through 0.2.7 this crate took whatever the first extrapolated iteration settled on:
//! thiophene at a textbook geometry came out 185 kcal/mol above its ground state, planar CH₃
//! 146 kcal/mol above, both reported as converged. The spherical-atom starting density has the
//! full symmetry of the geometry, no iteration can break a symmetry its input has, and DIIS is
//! as happy with a saddle point as with a minimum.
//!
//! So convergence is now a statement about the *kind* of stationary point, in three stages:
//!
//! 1. **Fixed point.** A-DIIS→CDIIS from the atomic superposition, for one or two spin channels
//!    alike. If it does not settle, a **geometric direct minimization** takes over: preconditioned
//!    steps along the orbital-rotation gradient with a line search on the energy, which cannot
//!    cycle because every accepted step goes downhill.
//! 2. **Stability.** The lowest eigenvalue of the orbital Hessian (real, internal rotations of the
//!    chosen reference) by a Davidson iteration on the Fock response. The start vector is a fixed
//!    pseudo-random one, so it overlaps every symmetry species — a start built from the frontier
//!    orbitals alone would inherit the very symmetry the check has to see past.
//! 3. **Descent.** A negative eigenvalue is a direction in which the energy falls. The orbitals
//!    are rotated along it and minimized again, until no such direction is left.
//!
//! The result is a **local minimum** of the energy within the chosen reference. It is not a proof
//! that no lower minimum exists elsewhere; no polynomial-time procedure gives one.

use rayon::prelude::*;

use crate::error::{Pm3Error, Result};
use crate::linalg::{symmetric_eigen, Matrix};
use crate::scf::ScfAccelerator;
use crate::scramble::{Scrambler, TURNS};

/// A curvature below this (eV) is a direction worth following. Exact zero modes — the free
/// rotation of an open shell in a spherical or axial atom — sit at zero to within the SCF's own
/// convergence, and must not be mistaken for one.
const INSTABILITY_THRESHOLD_EV: f64 = -1.0e-4;

/// One below this has a lower state at its end. Above it, not finding one means that there is none:
/// the curvature was that of a flat direction. The hole of a π radical in the field of a far neighbour
/// turns that easily, and there the state on top is a few meV above the one at the bottom.
const CLEAR_INSTABILITY_EV: f64 = -5.0e-3;

/// How many times a descent direction is followed before the state is reported as unstable.
const MAX_DESCENTS: usize = 8;

/// Commutator norm at which the direct minimization hands over to CDIIS for the last digits.
const POLISH_SWITCH: f64 = 5.0e-2;

/// What the engine needs to know about the Hamiltonian.
///
/// One entry of a `&[Matrix]` per spin channel: the total density for a restricted run, `(P_α,
/// P_β)` for an unrestricted one.
pub(crate) struct Problem<'a> {
    pub nao: usize,
    /// Occupied orbitals per channel.
    pub n_occ: Vec<usize>,
    /// Electrons per occupied orbital: 2 restricted, 1 per unrestricted channel.
    pub weight: f64,
    pub h_core: &'a Matrix,
    pub fock: &'a (dyn Fn(&[Matrix]) -> Result<Vec<Matrix>> + Sync + 'a),
    /// The part of the Fock matrices linear in the density.
    pub response: &'a (dyn Fn(&[Matrix]) -> Result<Vec<Matrix>> + Sync + 'a),
    /// Energy terms `½ Tr[P(H + F)]` leaves out (the lattice-sum corrections).
    pub energy_offset: &'a (dyn Fn(&[Matrix]) -> Result<f64> + Sync + 'a),
    pub scrambler: &'a Scrambler,
    /// The unit cell of a crystal. What it comes to at Γ matters less than for a molecule, and each
    /// start takes longer, so fewer are made.
    pub crystal: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Controls {
    pub max_iter: usize,
    pub e_tol: f64,
    pub p_tol: f64,
    pub accelerator: ScfAccelerator,
    pub adiis_switch: f64,
    /// Added to the virtual space while iterating (eV).
    pub level_shift: f64,
    /// The share of the old density kept in the new one while iterating.
    pub damping: f64,
    pub check_stability: bool,
    /// Search for other states also where the gap gives no reason to.
    pub always_search: bool,
    /// Passes that the extrapolation looks back on.
    pub history: usize,
}

/// A stationary point, or the best the budget allowed.
#[derive(Clone, Debug)]
pub(crate) struct Solution {
    pub densities: Vec<Matrix>,
    pub energies: Vec<Vec<f64>>,
    pub coeff: Vec<Matrix>,
    pub energy: f64,
    pub converged: bool,
    /// Passes of the run that produced this state (not the sum over discarded ones).
    pub iterations: usize,
    /// How far the worst convergence criterion was from its own tolerance, as a ratio.
    pub ratio: f64,
    /// `Some(true)` when the lowest orbital-rotation curvature was found non-negative,
    /// `Some(false)` when a descent direction was still open at the end, `None` if not checked.
    pub stable: Option<bool>,
    /// How many starts were solved in the search that this came out of.
    pub starts: usize,
    /// The energy of the first of them, if that converged.
    pub first: Option<f64>,
}

impl Problem<'_> {
    fn channels(&self) -> usize {
        self.n_occ.len()
    }

    /// The smallest gap of any channel.
    fn gap(&self, s: &Solution) -> f64 {
        (0..self.channels())
            .filter(|&c| self.n_occ[c] > 0 && self.n_occ[c] < s.energies[c].len())
            .map(|c| s.energies[c][self.n_occ[c]] - s.energies[c][self.n_occ[c] - 1])
            .fold(f64::INFINITY, f64::min)
    }

    fn energy(&self, p: &[Matrix], f: &[Matrix]) -> Result<f64> {
        let mut e = 0.0;
        for (pc, fc) in p.iter().zip(f) {
            e += 0.5 * (pc.frobenius_dot(self.h_core) + pc.frobenius_dot(fc));
        }
        Ok(e + (self.energy_offset)(p)?)
    }

    fn residual(&self, p: &[Matrix], f: &[Matrix]) -> (Vec<Matrix>, f64) {
        let errs: Vec<Matrix> = f.iter().zip(p).map(|(f, p)| commutator(f, p)).collect();
        let norm = errs
            .iter()
            .map(|e| e.as_slice().iter().map(|x| x * x).sum::<f64>())
            .sum::<f64>()
            .sqrt();
        (errs, norm)
    }
}

/// A closed shell with a wider gap than this (eV) is not searched for other states.
pub(crate) const SEARCH_GAP: f64 = 8.0;
/// The same for two or three atoms; see [`search_gap`].
const SMALL_SEARCH_GAP: f64 = 14.0;
/// Starts from the scrambled guess: usually, in the smallest molecules, and for open shells.
const SCRAMBLES: [u64; 3] = [2, 10, 20];
/// A closed shell with a gap below this (eV) is started as often as the smallest molecules are:
/// clusters of metal atoms have many states.
const NARROW_GAP: f64 = 5.5;
/// Starts with electrons moved, whatever they find.
const MAX_STARTS: u64 = 150;
/// Orbital energies (eV) closer than this belong to one level.
const SAME_LEVEL: f64 = 0.02;

/// An electron moved: the channel, the occupied level it leaves (counted down from the highest)
/// and the empty one it goes to (up from the lowest).
pub(crate) type Move = (usize, usize, usize);

/// What is tried on the best state so far: every move between the two highest occupied and the two
/// lowest empty levels of each channel, the frontier ones first, and the frontier ones of both
/// channels at once. In a molecule of two or three atoms the states are closer together and a try
/// costs nothing, so there the four highest and lowest take part.
pub(crate) fn moves(channels: usize, nao: usize) -> Vec<Vec<Move>> {
    let deep = nao <= SMALL_BASIS;
    let depth = if deep { 4 } else { 2 };
    let mut out: Vec<Vec<Move>> = Vec::new();
    for far in 0..2 * depth - 1 {
        for from in (0..=far).rev() {
            let to = far - from;
            if from < depth && to < depth {
                out.extend((0..channels).map(|c| vec![(c, from, to)]));
            }
        }
    }
    if channels == 2 {
        let first = if deep {
            &[(0, 0), (1, 0), (0, 1)][..]
        } else {
            &[(0, 0)][..]
        };
        for a in first {
            out.extend(first.iter().map(|b| vec![(0, a.0, a.1), (1, b.0, b.1)]));
        }
    }
    out
}

/// [`SEARCH_GAP`], or more for the smallest molecules, where a second minimum can lie across a wide
/// gap and a try costs nothing: TlH converges to a state 2.9 kcal/mol above its lowest with a gap
/// of 13.3 eV, and TlLi to one 52 above with 9.2. Not for a lone atom, though: a wide gap there
/// can be the 2s² ground state of beryllium, which a model may put above 2p².
pub(crate) fn search_gap(nao: usize) -> f64 {
    if nao <= LONE_ATOM {
        SEARCH_GAP + 0.5
    } else if nao <= SMALL_BASIS {
        SMALL_SEARCH_GAP
    } else {
        SEARCH_GAP
    }
}

/// See [`moves`].
const SMALL_BASIS: usize = 12;
/// An atom with an s and a p shell.
const LONE_ATOM: usize = 4;

/// How many scrambled guesses are tried first. With two of them radicals of ten atoms, bent well out
/// of shape, came out in different states in different orientations once in a hundred; the worst of
/// them did so still with ten, and in none of 400 with twenty.
pub(crate) fn scrambles(nao: usize, channels: usize) -> u64 {
    SCRAMBLES[if channels == 2 {
        2
    } else {
        usize::from(nao <= SMALL_BASIS)
    }]
}

/// Where the level `k` begins, going through `energies` in the order given.
pub(crate) fn level(energies: impl Iterator<Item = f64>, k: usize) -> Option<usize> {
    let (mut seen, mut last) = (0, None::<f64>);
    for (i, e) in energies.enumerate() {
        if let Some(l) = last {
            seen += usize::from((e - l).abs() > SAME_LEVEL);
        }
        if seen == k {
            return Some(i);
        }
        last = Some(e);
    }
    None
}

/// Whether other states may lie below `s`: an open shell, or a small gap.
fn ambiguous(problem: &Problem, s: &Solution) -> bool {
    let open_shell = problem.channels() == 2 && problem.n_occ[0] != problem.n_occ[1];
    open_shell
        || (0..problem.channels()).any(|c| {
            let (n, e) = (problem.n_occ[c], &s.energies[c]);
            n > 0 && n < e.len() && e[n] - e[n - 1] < search_gap(problem.nao)
        })
}

/// Find a stable self-consistent state from `guess`.
///
/// Radicals and triplets routinely have several orbital minima, and a stability analysis only
/// excludes the ones that are not minima at all; closed shells with a small gap (diatomics of
/// heavy elements above all) do too. So these are also solved from scrambled copies of the density,
/// and then from the lowest state found with one electron moved, over and over until none of the
/// [`moves`] leads any lower. The scrambling follows the shape of the molecule (see
/// [`crate::scramble`]), so what comes out hardly ever depends on the order of the atoms or the
/// orientation of the axes.
pub(crate) fn solve(
    problem: &Problem,
    guess: Vec<Matrix>,
    controls: &Controls,
) -> Result<Solution> {
    let best = solve_from(problem, guess.clone(), controls);
    let with_s_in_p = problem.scrambler.with_s_in_p(&guess);
    let first_energy = best
        .as_ref()
        .ok()
        .filter(|s| s.converged)
        .map(|s| s.first.unwrap_or(s.energy));
    let search = controls.always_search
        || !with_s_in_p.is_empty()
        || best.as_ref().map_or(true, |s| ambiguous(problem, s));
    if !(controls.check_stability && search && controls.max_iter >= 25) {
        return best;
    }
    let small = problem.nao <= SMALL_BASIS;
    let overfull = |s: &Solution| problem.scrambler.overfull(&s.densities);
    let mut found = Found {
        keep_overfull: matches!(&best, Ok(s) if s.converged && overfull(s)),
        overfull: None,
        seen: Vec::new(),
        lowest: Vec::new(),
        starts: 1,
        most: MOVED_FROM[usize::from(!small)],
    };
    let failed = match best {
        Ok(s) if s.converged => {
            found.insert(problem, s.energy, s);
            None
        }
        other => Some(other),
    };
    let gap = found.lowest.first().map_or(0.0, |(s, _)| problem.gap(s));
    let first = if problem.channels() == 1 && gap < NARROW_GAP {
        SCRAMBLES[1]
    } else {
        scrambles(problem.nao, problem.channels())
    };
    let charged: Vec<Vec<Matrix>> = (0..METALS_CHARGED)
        .filter_map(|seed| problem.scrambler.metals_charged(&guess, seed))
        .collect();
    for ways in charged.chunks(at_once(problem.nao)) {
        found.try_all(problem, ways.to_vec(), controls)?;
    }
    let (most_scrambles, most_moved) = if problem.crystal && !small {
        (2 * first, MAX_STARTS / 10)
    } else {
        (MOST_SCRAMBLES, MAX_STARTS)
    };
    if small || (problem.channels() == 1 && gap < NARROW_GAP) {
        let mut ways = filled_in_turn(problem);
        if problem.crystal && !small {
            ways.truncate(TURNS);
        }
        for ways in ways.chunks(at_once(problem.nao)) {
            found.try_all(problem, ways.to_vec(), controls)?;
        }
    }
    // The orbitals of the bare cores hold the electrons in quite another place than separate atoms do.
    let (_, bare) = symmetric_eigen(problem.h_core)?;
    let from_cores: Vec<Matrix> = (problem.n_occ.iter())
        .map(|&n| density_from_coeff(&bare, n, problem.weight))
        .collect();
    found.try_all(problem, vec![from_cores.clone(), from_cores], controls)?;
    for start in with_s_in_p {
        let ways = (0..6)
            .map(|s| {
                problem
                    .scrambler
                    .scrambled(&start, s, NOISE[s as usize % NOISE.len()])
            })
            .collect();
        found.try_all(problem, ways, controls)?;
    }
    let mut seeds = 0..first;
    loop {
        for batch in seeds
            .clone()
            .collect::<Vec<_>>()
            .chunks(at_once(problem.nao))
        {
            let starts = batch
                .iter()
                .map(|s| {
                    problem
                        .scrambler
                        .scrambled(&guess, *s, NOISE[*s as usize % NOISE.len()])
                })
                .collect();
            found.try_all(problem, starts, controls)?;
        }
        // A state that a few starts in twenty lead to is not alone: where the lowest was come upon
        // once or twice, one below it may not have been yet.
        let next = seeds.end + first.max(10);
        if found.times_lowest() >= CONFIRMED || next > most_scrambles {
            break;
        }
        seeds = seeds.end..next;
    }
    let moves = moves(problem.channels(), problem.nao);
    let mut tried = 0;
    while let Some(from) = found.next().filter(|_| tried < most_moved) {
        for moves in moves.chunks(at_once(problem.nao)) {
            let starts: Vec<_> = moves
                .iter()
                .filter_map(|m| excited(problem, &from, m))
                .enumerate()
                .map(|(i, p)| problem.scrambler.scrambled(&p, tried + i as u64, 0.05))
                .collect();
            tried += starts.len() as u64;
            found.try_all(problem, starts, controls)?;
        }
    }
    let starts = found.starts;
    let lowest = found.lowest.into_iter().next().map(|(s, _)| s);
    match (lowest.or(found.overfull), failed) {
        (Some(s), _) => Ok(Solution {
            starts,
            first: first_energy,
            ..s
        }),
        (None, Some(failed)) => failed,
        (None, None) => unreachable!("a state that converged is among those found"),
    }
}

/// Starts from separate atoms with some p orbitals full and others empty, which differ between the
/// channels if there are two.
fn filled_in_turn(problem: &Problem) -> Vec<Vec<Matrix>> {
    let channels = problem.channels();
    let atoms: Vec<Matrix> = (0..2 * TURNS)
        .map(|k| {
            let mut p = problem.scrambler.atoms_filled_in_turn(problem.nao, k);
            let share = 1.0 / channels as f64;
            p.as_mut_slice().iter_mut().for_each(|x| *x *= share);
            p
        })
        .collect();
    let mut out = Vec::new();
    for (k, a) in atoms.iter().enumerate() {
        // The two halves of the list belong together: all atoms alike, or not.
        let half = k / TURNS * TURNS;
        let others = if channels == 1 {
            k..k + 1
        } else {
            half..half + TURNS
        };
        for b in others {
            let both = [a.clone(), atoms[b].clone()];
            let start: Vec<Matrix> = both.into_iter().take(channels).collect();
            out.push(problem.scrambler.scrambled(&start, out.len() as u64, 0.05));
        }
    }
    out
}

/// The minimum next to the state `near`; what [`solve`] finds from `guess` without one, or when it is
/// lost.
pub(crate) fn solve_near(
    problem: &Problem,
    near: Option<Vec<Matrix>>,
    guess: Vec<Matrix>,
    controls: &Controls,
) -> Result<Solution> {
    if let Some(near) = near {
        match solve_from(problem, near, controls) {
            Ok(s) if s.converged => return Ok(s),
            _ => {}
        }
    }
    solve(problem, guess, controls)
}

/// How many starts are worked on side by side. In a large molecule there is enough to do in
/// parallel for one, and several would take the memory of several.
fn at_once(nao: usize) -> usize {
    if nao <= 120 {
        32
    } else {
        1
    }
}

/// How often the lowest state has to come up before the scrambling ends, and how many starts are
/// made at most until it does.
pub(crate) const CONFIRMED: usize = 3;
const MOST_SCRAMBLES: u64 = 100;

/// Starts with charges on the metal atoms, where there are several.
const METALS_CHARGED: u64 = 24;

/// How strongly the guess is scrambled, in turn. Some states are only reached from close to it.
const NOISE: [f64; 2] = [1.0, 0.3];

/// From how many of the lowest states electrons are then moved, in the smallest molecules and in others.
/// The way to the lowest state can start at one that is not the lowest so far.
const MOVED_FROM: [usize; 2] = [4, 1];

/// What a search has come across.
struct Found {
    /// The energy of every stationary point come to, and that of the minimum below it.
    seen: Vec<(f64, f64)>,
    /// The lowest minima, in order, and whether electrons have been moved in them.
    lowest: Vec<(Solution, bool)>,
    /// How many of them are kept.
    most: usize,
    /// How many starts there have been.
    starts: usize,
    /// Whether a state with an overfull atom counts like any other.
    keep_overfull: bool,
    /// The lowest of those that do not count.
    overfull: Option<Solution>,
}

impl Found {
    /// A minimum reached from a stationary point of energy `from`.
    fn insert(&mut self, problem: &Problem, from: f64, s: Solution) {
        self.seen.push((from, s.energy));
        // In PM3 five electrons too many on one sodium atom have less energy than an ordinary
        // chain of Na+ and Cl-, from the sixth pair on. It is a hole in the parameters and not a
        // state of matter, so the search does not go looking for it. Where the first iteration
        // ends in it already, as MOPAC's does then, it stands.
        if !self.keep_overfull && problem.scrambler.overfull(&s.densities) {
            let lower = |known: &Solution| known.energy <= s.energy;
            if !self.overfull.as_ref().is_some_and(lower) {
                self.overfull = Some(s);
            }
            return;
        }
        // The earlier one stands on a tie, so that rounding does not decide between equals.
        let same = |(known, _): &(Solution, bool)| (s.energy - known.energy).abs() < SAME_STATE;
        if self.lowest.iter().any(same) {
            return;
        }
        let at = self
            .lowest
            .partition_point(|(known, _)| known.energy < s.energy);
        self.lowest.insert(at, (s, false));
        self.lowest.truncate(self.most);
    }

    fn times_lowest(&self) -> usize {
        let Some((best, _)) = self.lowest.first() else {
            return 0;
        };
        let same = |(_, e): &&(f64, f64)| (e - best.energy).abs() < SAME_STATE;
        self.seen.iter().filter(same).count()
    }

    /// The lowest state in which no electrons have been moved.
    fn next(&mut self) -> Option<Solution> {
        let (s, done) = self.lowest.iter_mut().find(|(_, done)| !done)?;
        *done = true;
        Some(s.clone())
    }

    /// Solve from each of `starts`, and look closer at what is new. One that fails says nothing.
    fn try_all(
        &mut self,
        problem: &Problem,
        starts: Vec<Vec<Matrix>>,
        controls: &Controls,
    ) -> Result<()> {
        self.starts += starts.len();
        let stop = crate::interrupt::Token::current();
        // What an iteration comes to depends on its extrapolation as well as on its start, so every
        // second one goes the other way.
        let other = Controls {
            accelerator: match controls.accelerator {
                ScfAccelerator::AdiisCdiis => ScfAccelerator::Cdiis,
                given => given,
            },
            ..*controls
        };
        let converged: Vec<Result<Solution>> = starts
            .into_par_iter()
            .enumerate()
            .map(|(i, p)| {
                let controls = if i % 2 == 1 { &other } else { controls };
                stop.scope(|| converge(problem, p, controls))
            })
            .collect();
        let mut new: Vec<Solution> = Vec::new();
        let mut again = Vec::new();
        for s in converged.into_iter().flatten().filter(|s| s.converged) {
            let same = |e: f64| (e - s.energy).abs() < SAME_STATE;
            if self.seen.iter().any(|x| same(x.0)) || new.iter().any(|x| same(x.energy)) {
                again.push(s.energy);
            } else {
                new.push(s);
            }
        }
        let minima: Vec<(f64, Result<Solution>)> = new
            .into_par_iter()
            .map(|s| (s.energy, stop.scope(|| descend(problem, s, controls))))
            .collect();
        // What was stopped has failed and says nothing; that everything was is another matter.
        stop.check()?;
        for (from, s) in minima {
            if let Some(s) = s.ok().filter(|s| s.converged) {
                self.insert(problem, from, s);
            }
        }
        for e in again {
            if let Some(&known) = self.seen.iter().find(|x| (x.0 - e).abs() < SAME_STATE) {
                self.seen.push(known);
            }
        }
        Ok(())
    }
}

/// States whose energies (eV) differ by less are one.
pub(crate) const SAME_STATE: f64 = 1.0e-5;

/// The density of `s` with electrons moved: a start in another symmetry, which no scrambling of a
/// symmetric guess reliably reaches. `None` if there is no such level.
fn excited(problem: &Problem, s: &Solution, moves: &[Move]) -> Option<Vec<Matrix>> {
    let mut out = s.densities.clone();
    for &(c, from, to) in moves {
        let (n, e) = (problem.n_occ[c], &s.energies[c]);
        let down = level(e[..n].iter().rev().copied(), from)?;
        let up = level(e[n..].iter().copied(), to)?;
        let (from, to) = (n - 1 - down, n + up);
        let orbitals = &s.coeff[c];
        for i in 0..problem.nao {
            for j in 0..problem.nao {
                out[c][(i, j)] += problem.weight
                    * (orbitals[(i, to)] * orbitals[(j, to)]
                        - orbitals[(i, from)] * orbitals[(j, from)]);
            }
        }
    }
    Some(out)
}

/// A stationary point, followed down until it is a minimum.
fn solve_from(problem: &Problem, guess: Vec<Matrix>, controls: &Controls) -> Result<Solution> {
    let found = converge(problem, guess, controls)?;
    if !found.converged || !controls.check_stability {
        return Ok(found);
    }
    let first = Some(found.energy);
    Ok(Solution {
        first,
        ..descend(problem, found, controls)?
    })
}

/// On from a stationary point, as long as there is a way down.
fn descend(problem: &Problem, mut best: Solution, controls: &Controls) -> Result<Solution> {
    for _ in 0..MAX_DESCENTS {
        let Some((curvature, mode)) = descent_direction(problem, &best)? else {
            best.stable = Some(true);
            return Ok(best);
        };
        let Some(next) = follow(problem, &best, &mode, controls)? else {
            best.stable = Some(is_flat(curvature));
            return Ok(best);
        };
        // See `Found::insert`: the way down from here leads to a state that does not count.
        let overfull = |s: &Solution| problem.scrambler.overfull(&s.densities);
        if overfull(&next) && !overfull(&best) {
            best.stable = Some(false);
            return Ok(best);
        }
        best = next;
    }
    best.stable = Some(descent_direction(problem, &best)?.is_none_or(|(c, _)| is_flat(c)));
    Ok(best)
}

/// Fixed-point iteration, falling back to direct minimization if it does not settle.
fn converge(problem: &Problem, guess: Vec<Matrix>, controls: &Controls) -> Result<Solution> {
    let first = fixed_point(problem, guess, controls, controls.accelerator);
    match first {
        Ok(s) if s.converged => Ok(s),
        // A handful of iterations is a caller asking what a handful of iterations gives, or a
        // test that non-convergence is reported. Rescuing it would answer a different question.
        Ok(s) if controls.max_iter < 25 => Ok(s),
        Ok(s) => match minimize(problem, s.densities.clone(), controls) {
            Ok(m) if m.converged => Ok(m),
            _ => Ok(s),
        },
        Err(e) => Err(e),
    }
}

/// Plain or accelerated Roothaan iteration.
fn fixed_point(
    problem: &Problem,
    guess: Vec<Matrix>,
    controls: &Controls,
    accel: ScfAccelerator,
) -> Result<Solution> {
    let nao = problem.nao;
    let nc = problem.channels();
    let mut p = guess;
    let mut energies = vec![vec![0.0; nao]; nc];
    let mut coeff = vec![Matrix::zeros(nao, nao); nc];
    let mut converged = false;
    let mut iterations = 0;
    let mut ratio = f64::INFINITY;
    let mut e_old = 0.0;
    // Packed triangles, not dense matrices: see `Tri`. At 1602 AOs the three depth-8 histories
    // go from 492 MB to 246 MB, and to 164 MB for a CDIIS-only run, where the density history
    // is not built at all. The spin channels are laid end to end, which preserves the Frobenius
    // product of the stacked matrix exactly.
    let mut hist = History::new(
        nc,
        nao,
        accel == ScfAccelerator::AdiisCdiis,
        controls.history,
    );

    for iter in 0..controls.max_iter {
        iterations = iter + 1;
        crate::interrupt::check()?;
        let f = { (problem.fock)(&p)? };
        let energy = problem.energy(&p, &f)?;
        let (errs, err_norm) = { problem.residual(&p, &f) };
        // **Diverged**, rather than "not converged yet". Once a non-finite value reaches the
        // density every tolerance comparison below is false — because every comparison against
        // `NaN` is — so the loop would run to the limit and then report `error=NaN`.
        if !energy.is_finite() || !err_norm.is_finite() {
            return Err(Pm3Error::ScfNotConverged {
                iterations: iter + 1,
                error: f64::INFINITY,
                diagnosis: None,
            });
        }
        let mut weight = 0.0;
        let extrapolated = {
            if accel != ScfAccelerator::None {
                hist.push(&p, &f, &errs);
            }
            match accel {
                ScfAccelerator::None => None,
                // Nothing left to extrapolate: the errors are round-off, and so would be the
                // coefficients fitted to them.
                _ if err_norm < 1.0e-10 => None,
                ScfAccelerator::Cdiis => hist.cdiis(),
                ScfAccelerator::AdiisCdiis if err_norm > controls.adiis_switch => {
                    // A-DIIS coefficients live on the simplex, so their weight is 1.
                    hist.adiis().map(|m| (m, 1.0))
                }
                ScfAccelerator::AdiisCdiis => hist.cdiis(),
            }
        };
        // A non-finite extrapolation is a dropped step, not a failed run.
        let f_use = match extrapolated {
            Some((x, w)) if x.iter().all(|m| m.as_slice().iter().all(|v| v.is_finite())) => {
                weight = w;
                x
            }
            _ => f,
        };
        let mut p_new = Vec::with_capacity(nc);
        for (c, fc) in f_use.iter().enumerate() {
            let n_occ = problem.n_occ[c];
            let shifted = shift_virtuals(fc, &p[c], controls.level_shift, problem.weight);
            let (mut eps, vec) = symmetric_eigen(shifted.as_ref().unwrap_or(fc))?;
            // `F + shift (1 − P)` leaves the occupied values alone and raises each virtual one by
            // the shift, a convergence aid that must not show in the orbital energies.
            eps.iter_mut()
                .skip(n_occ)
                .for_each(|e| *e -= controls.level_shift);
            let mut new = density_from_coeff(&vec, n_occ, problem.weight);
            if controls.damping > 0.0 {
                for (n, o) in new.as_mut_slice().iter_mut().zip(p[c].as_slice()) {
                    *n += controls.damping * (o - *n);
                }
            }
            p_new.push(new);
            energies[c] = eps;
            coeff[c] = vec;
        }
        let dp: f64 = p_new.iter().zip(&p).map(|(a, b)| rms_diff(a, b)).sum();
        let de = (energy - e_old).abs();
        if scf_debug() {
            // The gap is the band-crossing diagnostic: sharp aufbau occupies the lowest `n_occ`
            // orbitals, so a gap that closes means the occupied *set* can change identity between
            // iterations, which is the classic driver of an SCF that will not settle.
            let gap = (0..nc)
                .filter(|&c| problem.n_occ[c] > 0 && problem.n_occ[c] < nao)
                .map(|c| energies[c][problem.n_occ[c]] - energies[c][problem.n_occ[c] - 1])
                .fold(f64::INFINITY, f64::min);
            eprintln!(
                "  scf {:4}  E {energy:>16.8}  dE {de:>10.3e}  dP {dp:>10.3e}  |[F,P]| \
                 {err_norm:>10.3e}  gap {gap:>9.4} eV  diis w {weight:>8.2}",
                iter + 1,
            );
        }
        p = p_new;
        e_old = energy;
        // A vanishing commutator alone is not convergence: two determinants built on separated
        // fragments each commute with their own Fock matrix, and aufbau can hop between them for
        // ever at one energy. The density has to have stopped moving too.
        // Nor is a density that has: the first guess of a highly charged cation has the electrons of the
        // neutral atoms and so an energy too low to be left by A-DIIS, which then returns the same
        // density pass after pass, far from self-consistent.
        ratio = crate::scf::tolerance_ratio(de, controls.e_tol, dp, controls.p_tol);
        let settled = (dp < controls.p_tol && err_norm < 1.0e5 * controls.p_tol)
            || (err_norm < controls.p_tol.clamp(1.0e-10, 1.0e-7) && dp < 1.0e-4);
        if iter > 0 && de < controls.e_tol && settled {
            converged = true;
            break;
        }
        if iter > 2 && err_norm < 1.0e-9 && dp > 1.0e-3 {
            break;
        }
    }
    let f = (problem.fock)(&p)?;
    let energy = problem.energy(&p, &f)?;
    if !energy.is_finite() {
        return Err(Pm3Error::ScfNotConverged {
            iterations,
            error: f64::INFINITY,
            diagnosis: None,
        });
    }
    Ok(Solution {
        densities: p,
        energies,
        coeff,
        energy,
        converged,
        iterations,
        ratio,
        stable: None,
        starts: 1,
        first: None,
    })
}

/// `F + shift (1 − P)`, or nothing where there is no shift.
fn shift_virtuals(f: &Matrix, p: &Matrix, shift: f64, weight: f64) -> Option<Matrix> {
    if shift == 0.0 {
        return None;
    }
    let mut out = f.clone();
    for i in 0..f.rows {
        for j in 0..f.cols {
            let one = f64::from(u8::from(i == j));
            out[(i, j)] += shift * (one - p[(i, j)] / weight);
        }
    }
    Some(out)
}

/// One spin channel's orbitals, occupied and virtual blocks each diagonalizing their own part of
/// the Fock matrix. At a stationary point these are the canonical orbitals; away from one they
/// are the basis in which the orbital-energy preconditioner is diagonal.
struct Orbitals {
    occ: Matrix,
    vir: Matrix,
    eps_occ: Vec<f64>,
    eps_vir: Vec<f64>,
    /// `F_vo`, the gradient of the energy with respect to `occ += vir · x` up to a constant.
    gradient: Matrix,
}

impl Orbitals {
    fn new(occ: &Matrix, vir: &Matrix, f: &Matrix) -> Result<Self> {
        let (eps_occ, occ) = semicanonical(occ, f)?;
        let (eps_vir, vir) = semicanonical(vir, f)?;
        let gradient = vir.transpose_matmul(&f.matmul(&occ));
        Ok(Self {
            occ,
            vir,
            eps_occ,
            eps_vir,
            gradient,
        })
    }

    /// Occupied and virtual spaces of a density, taken from its eigenvectors.
    fn split(p: &Matrix, n_occ: usize) -> Result<(Matrix, Matrix)> {
        let (_, v) = symmetric_eigen(p)?;
        // Ascending occupations: the occupied orbitals are the last `n_occ` columns.
        let n = p.rows;
        Ok((columns(&v, n - n_occ, n), columns(&v, 0, n - n_occ)))
    }

    /// Rotate by `x` (virtual × occupied). The two new blocks are orthogonal to each other for
    /// any `x`, so each only has to be orthonormalized within itself.
    fn rotated(&self, x: &Matrix) -> Result<(Matrix, Matrix)> {
        let mut occ = self.vir.matmul(x);
        for (a, b) in occ.as_mut_slice().iter_mut().zip(self.occ.as_slice()) {
            *a += b;
        }
        let mut vir = self.occ.matmul_transpose(x);
        for (a, b) in vir.as_mut_slice().iter_mut().zip(self.vir.as_slice()) {
            *a = b - *a;
        }
        Ok((orthonormalized(&occ)?, orthonormalized(&vir)?))
    }
}

fn columns(m: &Matrix, from: usize, to: usize) -> Matrix {
    let mut out = Matrix::zeros(m.rows, to - from);
    for i in 0..m.rows {
        for j in from..to {
            out[(i, j - from)] = m[(i, j)];
        }
    }
    out
}

fn semicanonical(c: &Matrix, f: &Matrix) -> Result<(Vec<f64>, Matrix)> {
    if c.cols == 0 {
        return Ok((Vec::new(), c.clone()));
    }
    let block = c.transpose_matmul(&f.matmul(c));
    let (eps, u) = symmetric_eigen(&block)?;
    Ok((eps, c.matmul(&u)))
}

/// Löwdin orthonormalization, `C (CᵀC)^{-1/2}`.
fn orthonormalized(c: &Matrix) -> Result<Matrix> {
    if c.cols == 0 {
        return Ok(c.clone());
    }
    let (s, u) = symmetric_eigen(&c.transpose_matmul(c))?;
    let mut scaled = u.clone();
    for i in 0..u.rows {
        for j in 0..u.cols {
            scaled[(i, j)] /= s[j].max(1.0e-300).sqrt();
        }
    }
    Ok(c.matmul(&scaled.matmul_transpose(&u)))
}

fn occupied_density(occ: &Matrix, weight: f64) -> Matrix {
    let mut p = occ.matmul_transpose(occ);
    if weight != 1.0 {
        for v in p.as_mut_slice() {
            *v *= weight;
        }
    }
    p
}

/// Geometric direct minimization from the occupied space of `densities`.
///
/// Slower per digit than DIIS and immune to its failure modes: a step is taken only if the
/// energy falls, so the iteration cannot oscillate between two determinants, which is how a
/// stretched open-shell bond defeats every extrapolation of the Fock matrix.
fn minimize(problem: &Problem, densities: Vec<Matrix>, controls: &Controls) -> Result<Solution> {
    let mut spaces = Vec::new();
    for (c, p) in densities.iter().enumerate() {
        spaces.push(Orbitals::split(p, problem.n_occ[c])?);
    }
    minimize_from(problem, spaces, controls)
}

fn minimize_from(
    problem: &Problem,
    mut spaces: Vec<(Matrix, Matrix)>,
    controls: &Controls,
) -> Result<Solution> {
    let density = |spaces: &[(Matrix, Matrix)]| -> Vec<Matrix> {
        spaces
            .iter()
            .map(|(occ, _)| occupied_density(occ, problem.weight))
            .collect()
    };
    let budget = controls.max_iter.saturating_mul(4);
    let mut p = density(&spaces);
    let mut f = (problem.fock)(&p)?;
    let mut energy = problem.energy(&p, &f)?;
    if !energy.is_finite() {
        return Err(Pm3Error::ScfNotConverged {
            iterations: 1,
            error: f64::INFINITY,
            diagnosis: None,
        });
    }
    let mut passes = 1;
    let mut polish_below = POLISH_SWITCH;
    let mut stalled = 0;
    // Grows while the curvature along the path is negative: near the top of a ridge the gradient
    // is tiny and points the right way, and unit steps would creep down it forever.
    let mut stretch = 1.0_f64;
    // Each cycle writes the occupied space as `O + V x` over a fixed pair of semicanonical
    // blocks and runs L-BFGS on `x`, with the orbital-energy differences of the reference as the
    // initial inverse Hessian. The coordinates are exact at any `x`, so the only reason to start
    // a new cycle is that the reference has gone stale.
    while passes < budget {
        let (_, residual) = problem.residual(&p, &f);
        if residual < 1.0e-6 {
            break;
        }
        let mut frame = Vec::new();
        for ((occ, vir), fc) in spaces.iter().zip(&f) {
            frame.push(Orbitals::new(occ, vir, fc)?);
        }
        let dims: Vec<(usize, usize)> = frame.iter().map(|o| (o.vir.cols, o.occ.cols)).collect();
        let mut inverse_gap = Vec::new();
        let mut g = Vec::new();
        for o in &frame {
            for ev in &o.eps_vir {
                for eo in &o.eps_occ {
                    // Shifted, so that an inverted pair still gets a positive curvature.
                    inverse_gap.push(1.0 / ((ev - eo).max(0.0) + 0.5));
                }
            }
            g.extend_from_slice(o.gradient.as_slice());
        }
        let split = |x: &[f64]| -> Vec<Matrix> {
            let mut at = 0;
            dims.iter()
                .map(|&(nv, no)| {
                    let m = Matrix::from_row_major(nv, no, x[at..at + nv * no].to_vec());
                    at += nv * no;
                    m
                })
                .collect()
        };
        let mut x = vec![0.0; g.len()];
        let mut pairs: Vec<(Vec<f64>, Vec<f64>, f64)> = Vec::new();
        let energy_at_start = energy;
        for _ in 0..25 {
            let mut d = two_loop(&g, &pairs, &inverse_gap);
            if dot(&d, &g) >= 0.0 {
                pairs.clear();
                d = two_loop(&g, &pairs, &inverse_gap);
            }
            let slope = 2.0 * problem.weight * dot(&d, &g);
            let largest = d.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let mut length = (0.6 / largest.max(1.0e-300)).min(stretch);
            let mut accepted = false;
            for _ in 0..12 {
                let trial: Vec<f64> = x.iter().zip(&d).map(|(a, b)| a + length * b).collect();
                let blocks = split(&trial);
                let mut moved = Vec::new();
                for (o, xc) in frame.iter().zip(&blocks) {
                    moved.push(o.rotated(xc)?);
                }
                let pt = density(&moved);
                let ft = (problem.fock)(&pt)?;
                let et = problem.energy(&pt, &ft)?;
                passes += 1;
                let noise = 1.0e-12 * energy.abs().max(1.0);
                if et.is_finite() && et <= energy + 1.0e-4 * length * slope + noise {
                    let mut gt = Vec::with_capacity(g.len());
                    for ((xc, (occ, vir)), fc) in blocks.iter().zip(&moved).zip(&ft) {
                        gt.extend_from_slice(grassmann_gradient(xc, occ, vir, fc)?.as_slice());
                    }
                    let step: Vec<f64> = trial.iter().zip(&x).map(|(a, b)| a - b).collect();
                    let change: Vec<f64> = gt.iter().zip(&g).map(|(a, b)| a - b).collect();
                    let curvature = dot(&step, &change);
                    if curvature > 1.0e-10 * dot(&change, &change).max(1.0e-300) {
                        pairs.push((step, change, 1.0 / curvature));
                        if pairs.len() > 12 {
                            pairs.remove(0);
                        }
                        stretch = 1.0;
                    } else {
                        pairs.clear();
                        stretch = (4.0 * stretch).min(1.0e6);
                    }
                    (x, g, spaces, p, f, energy) = (trial, gt, moved, pt, ft, et);
                    accepted = true;
                    break;
                }
                length *= 0.35;
            }
            let (_, residual) = problem.residual(&p, &f);
            if scf_debug() {
                eprintln!("  descent {passes:4}  E {energy:>16.8}  |[F,P]| {residual:>10.3e}");
            }
            if residual < polish_below {
                let polished = fixed_point(problem, p.clone(), controls, ScfAccelerator::Cdiis);
                if let Ok(s) = polished {
                    if s.converged && s.energy <= energy + 1.0e-8 * energy.abs().max(1.0) {
                        return Ok(Solution {
                            iterations: passes + s.iterations,
                            ..s
                        });
                    }
                }
                polish_below *= 0.02;
            }
            if !accepted || residual < 1.0e-6 || passes >= budget {
                break;
            }
            if x.iter().any(|v| v.abs() > 0.7) {
                break;
            }
        }
        // Two fresh frames in a row without progress: this is as far as the energy resolves it.
        stalled = if energy < energy_at_start - 1.0e-11 * energy.abs().max(1.0) {
            0
        } else {
            stalled + 1
        };
        if stalled >= 2 {
            break;
        }
    }
    let (_, residual) = problem.residual(&p, &f);
    finish(problem, &spaces, &f, energy, passes, residual)
}

/// L-BFGS direction `−H g` with a diagonal initial inverse Hessian.
pub(crate) fn two_loop(g: &[f64], pairs: &[(Vec<f64>, Vec<f64>, f64)], h0: &[f64]) -> Vec<f64> {
    let mut q = g.to_vec();
    let mut alpha = vec![0.0; pairs.len()];
    for (k, (s, y, rho)) in pairs.iter().enumerate().rev() {
        alpha[k] = rho * dot(s, &q);
        for (qi, yi) in q.iter_mut().zip(y) {
            *qi -= alpha[k] * yi;
        }
    }
    for (qi, h) in q.iter_mut().zip(h0) {
        *qi *= h;
    }
    for (k, (s, y, rho)) in pairs.iter().enumerate() {
        let beta = rho * dot(y, &q);
        for (qi, si) in q.iter_mut().zip(s) {
            *qi += (alpha[k] - beta) * si;
        }
    }
    for v in &mut q {
        *v = -*v;
    }
    q
}

/// `∂E/∂x` (up to the constant `2 × weight`) for occupied orbitals spanning `O + V x`.
///
/// With `P = Y (YᵀY)⁻¹ Yᵀ` and `Y = O + V x`, `∂E/∂x = Vᵀ (1 − P) F Y (YᵀY)⁻¹`, and in the
/// orthonormalized blocks this is `(1 + x xᵀ)^{-1/2} F_vo (1 + xᵀ x)^{-1/2}`.
fn grassmann_gradient(x: &Matrix, occ: &Matrix, vir: &Matrix, f: &Matrix) -> Result<Matrix> {
    if x.rows == 0 || x.cols == 0 {
        return Ok(x.clone());
    }
    let vo = vir.transpose_matmul(&f.matmul(occ));
    Ok(inverse_root_plus_one(&x.matmul_transpose(x))?
        .matmul(&vo)
        .matmul(&inverse_root_plus_one(&x.transpose_matmul(x))?))
}

/// `(1 + A)^{-1/2}` for a positive semidefinite `A`.
fn inverse_root_plus_one(a: &Matrix) -> Result<Matrix> {
    let (s, u) = symmetric_eigen(a)?;
    let mut scaled = u.clone();
    for i in 0..u.rows {
        for j in 0..u.cols {
            scaled[(i, j)] /= (1.0 + s[j].max(0.0)).sqrt();
        }
    }
    Ok(scaled.matmul_transpose(&u))
}

/// Package a directly minimized state. The occupied block comes first whatever its orbital
/// energies, because it is the occupied block that defines the state.
fn finish(
    problem: &Problem,
    spaces: &[(Matrix, Matrix)],
    f: &[Matrix],
    energy: f64,
    iterations: usize,
    residual: f64,
) -> Result<Solution> {
    let nao = problem.nao;
    let (mut densities, mut energies, mut coeff) = (Vec::new(), Vec::new(), Vec::new());
    for ((occ, vir), fc) in spaces.iter().zip(f) {
        let o = Orbitals::new(occ, vir, fc)?;
        densities.push(occupied_density(&o.occ, problem.weight));
        let mut c = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..o.occ.cols {
                c[(i, j)] = o.occ[(i, j)];
            }
            for j in 0..o.vir.cols {
                c[(i, o.occ.cols + j)] = o.vir[(i, j)];
            }
        }
        coeff.push(c);
        let mut e = o.eps_occ;
        e.extend(o.eps_vir);
        energies.push(e);
    }
    Ok(Solution {
        densities,
        energies,
        coeff,
        energy,
        converged: residual < 1.0e-5,
        iterations,
        ratio: residual / 1.0e-5,
        stable: None,
        starts: 1,
        first: None,
    })
}

/// Whether a curvature is nothing to worry about when following it led nowhere.
pub(crate) fn is_flat(curvature: f64) -> bool {
    curvature > CLEAR_INSTABILITY_EV
}

/// A direction in orbital-rotation space along which the energy falls, after its curvature, or
/// `None` if the lowest is not negative.
///
/// Davidson on `(H x)_vo = (ε_v − ε_o) x_vo + ⟨v|δF[x]|o⟩`. The iteration stops as soon as the lowest
/// Rayleigh quotient is negative by clearly more than its residual, or once the lowest Ritz values
/// have converged and are not.
fn descent_direction(problem: &Problem, s: &Solution) -> Result<Option<(f64, Vec<Matrix>)>> {
    let nao = problem.nao;
    let blocks: Vec<(Matrix, Matrix)> = (0..problem.channels())
        .map(|c| {
            let no = problem.n_occ[c];
            (columns(&s.coeff[c], 0, no), columns(&s.coeff[c], no, nao))
        })
        .collect();
    let dims: Vec<(usize, usize)> = blocks.iter().map(|(o, v)| (v.cols, o.cols)).collect();
    let dim: usize = dims.iter().map(|(v, o)| v * o).sum();
    if dim == 0 {
        return Ok(None);
    }
    let mut diag = Vec::with_capacity(dim);
    for (c, &(nv, no)) in dims.iter().enumerate() {
        for v in 0..nv {
            for i in 0..no {
                diag.push(s.energies[c][no + v] - s.energies[c][i]);
            }
        }
    }
    let split = |x: &[f64]| -> Vec<Matrix> {
        let mut at = 0;
        dims.iter()
            .map(|&(nv, no)| {
                let m = Matrix::from_row_major(nv, no, x[at..at + nv * no].to_vec());
                at += nv * no;
                m
            })
            .collect()
    };
    let apply = |x: &[f64]| -> Result<Vec<f64>> {
        let dp: Vec<Matrix> = split(x)
            .iter()
            .zip(&blocks)
            .map(|(xc, (occ, vir))| {
                let half = vir.matmul(xc).matmul_transpose(occ);
                let mut d = half.transpose();
                for (a, b) in d.as_mut_slice().iter_mut().zip(half.as_slice()) {
                    *a = problem.weight * (*a + b);
                }
                d
            })
            .collect();
        let df = (problem.response)(&dp)?;
        let mut out: Vec<f64> = x.iter().zip(&diag).map(|(a, d)| a * d).collect();
        let mut at = 0;
        for (fc, (occ, vir)) in df.iter().zip(&blocks) {
            let vo = vir.transpose_matmul(&fc.matmul(occ));
            for v in vo.as_slice() {
                out[at] += v;
                at += 1;
            }
        }
        Ok(out)
    };

    Ok(lowest_mode(&diag, ambiguous(problem, s), apply)?.map(|(c, x)| (c, split(&x))))
}

/// The lowest eigenvalue of a symmetric operator and its eigenvector, if that eigenvalue is below
/// `INSTABILITY_THRESHOLD_EV`: see [`descent_direction`]. `diag` approximates its diagonal.
///
/// That the lowest value found is positive proves nothing by itself: the iteration may sit on an
/// eigenvector of one symmetry while a lower one of another is still a small part of the search
/// space. A `thorough` search therefore follows the three lowest at once and converges the first
/// tightly before it says that there is none.
pub(crate) fn lowest_mode(
    diag: &[f64],
    thorough: bool,
    apply: impl Fn(&[f64]) -> Result<Vec<f64>>,
) -> Result<Option<(f64, Vec<f64>)>> {
    let mut found = davidson(
        diag,
        if thorough { 3 } else { 1 },
        if thorough { 48 } else { 28 },
        if thorough { 3 } else { 0 },
        // Converged enough to *use* as a direction, not only to know its sign.
        |value, residual| value < INSTABILITY_THRESHOLD_EV && residual < 0.3 * value.abs(),
        |root, value, residual| match (thorough, root) {
            _ if root == 0 && value < INSTABILITY_THRESHOLD_EV => false,
            (false, _) => residual < (0.15 * value.abs()).max(2.0e-3),
            (true, 0) => residual < 5.0e-3,
            (true, _) => residual < 5.0e-2,
        },
        apply,
    )?;
    found.truncate(1);
    Ok(found
        .pop()
        .filter(|(value, _)| *value < INSTABILITY_THRESHOLD_EV))
}

/// Powers of the scaled operator that [`davidson`] starts from.
const KRYLOV_STEPS: usize = 5;

/// Block Davidson for the `roots` lowest eigenpairs of a symmetric operator whose diagonal is about
/// `diag`. It returns what it has as soon as `at_once` holds for the value and the residual norm of
/// the lowest, once `enough` holds for all, or when the space and the restarts are used up.
fn davidson(
    diag: &[f64],
    roots: usize,
    max_space: usize,
    mut restarts: usize,
    at_once: impl Fn(f64, f64) -> bool,
    enough: impl Fn(usize, f64, f64) -> bool,
    apply: impl Fn(&[f64]) -> Result<Vec<f64>>,
) -> Result<Vec<(f64, Vec<f64>)>> {
    let dim = diag.len();
    let roots = roots.min(dim);
    let max_space = max_space.min(dim);
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut images: Vec<Vec<f64>> = Vec::new();
    // Fixed pseudo-random vectors weighted towards small gaps.
    let scaled = |mut x: Vec<f64>| -> Vec<f64> {
        for (x, d) in x.iter_mut().zip(diag) {
            *x /= d.max(0.0) + 1.0;
        }
        x
    };
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut pending: Vec<Vec<f64>> = (0..roots)
        .map(|_| {
            let mut next = || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            };
            scaled(diag.iter().map(|_| next()).collect())
        })
        .collect();
    // What moves an electron between two distant molecules is an eigenvector by itself, often the
    // one with the smallest gap, and says nothing about the others. An iteration that looks only at
    // the lowest values settles on a few of those and stops, with a negative one still ahead of it.
    // In `(D + 1)⁻¹ A` they are nowhere near the end of the spectrum and what is soft is, so a few
    // powers of it on the random vectors come first.
    for step in 0..=KRYLOV_STEPS {
        let before = basis.len();
        for x in pending.drain(..) {
            if let Some(x) = orthonormal(x, &basis).filter(|_| basis.len() < max_space) {
                images.push(apply(&x)?);
                basis.push(x);
            }
        }
        if step < KRYLOV_STEPS && basis.len() > before && basis.len() + roots <= max_space {
            pending = images[before..].iter().cloned().map(scaled).collect();
        } else {
            break;
        }
    }
    let mut before = 0;
    loop {
        for x in pending.drain(..) {
            if let Some(x) = orthonormal(x, &basis).filter(|_| basis.len() < max_space) {
                images.push(apply(&x)?);
                basis.push(x);
            }
        }
        let m = basis.len();
        // A vanishing correction means the space is exhausted.
        let exhausted = m == before;
        before = m;
        let mut small = Matrix::zeros(m, m);
        for i in 0..m {
            for j in 0..m {
                small[(i, j)] = 0.5 * (dot(&basis[i], &images[j]) + dot(&basis[j], &images[i]));
            }
        }
        let (values, vectors) = symmetric_eigen(&small)?;
        let combine = |of: &[Vec<f64>], root: usize| -> Vec<f64> {
            let mut x = vec![0.0; dim];
            for (k, v) in of.iter().enumerate() {
                let w = vectors[(k, root)];
                for (xi, vi) in x.iter_mut().zip(v) {
                    *xi += w * vi;
                }
            }
            x
        };
        let mut settled = true;
        let mut found = Vec::new();
        for root in 0..roots.min(m) {
            let value = values[root];
            let x = combine(&basis, root);
            let mut r = combine(&images, root);
            for (ri, xi) in r.iter_mut().zip(&x) {
                *ri -= value * xi;
            }
            let rnorm = dot(&r, &r).sqrt();
            found.push((value, x));
            if root == 0 {
                if scf_debug() {
                    eprintln!(
                        "  stability {m:3}  lowest curvature {value:>10.5} eV  residual {rnorm:.2e}"
                    );
                }
                if at_once(value, rnorm) {
                    return Ok(found);
                }
            }
            if enough(root, value, rnorm) {
                continue;
            }
            settled = false;
            for (ri, d) in r.iter_mut().zip(diag) {
                let den = d - value;
                *ri /= if den.abs() < 0.1 {
                    0.1_f64.copysign(den)
                } else {
                    den
                };
            }
            pending.push(r);
        }
        if m >= dim || exhausted || settled || (m >= max_space && restarts == 0) {
            return Ok(found);
        }
        if m >= max_space {
            restarts -= 1;
            let keep = (2 * roots).min(m);
            let kept: Vec<_> = (0..keep)
                .map(|root| (combine(&basis, root), combine(&images, root)))
                .collect();
            (basis, images) = kept.into_iter().unzip();
            before = basis.len();
        }
    }
}

/// What is left of `x` beside `basis`, normalized; `None` if that is nothing.
fn orthonormal(mut x: Vec<f64>, basis: &[Vec<f64>]) -> Option<Vec<f64>> {
    for _ in 0..2 {
        for b in basis {
            let o = dot(b, &x);
            for (xi, bi) in x.iter_mut().zip(b) {
                *xi -= o * bi;
            }
        }
    }
    let norm = dot(&x, &x).sqrt();
    if norm.is_nan() || norm <= 1.0e-9 {
        return None;
    }
    for v in &mut x {
        *v /= norm;
    }
    Some(x)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// How far (radians) an unstable mode is followed to look for a lower energy.
pub(crate) const FAR: [f64; 4] = [0.6, -0.6, 0.25, -0.25];
/// And where all of these lie on the other side of the well.
pub(crate) const NEAR: [f64; 6] = [0.1, -0.1, 0.04, -0.04, 0.015, -0.015];

/// Rotate along `mode`, minimize, and return the result if it is lower.
///
/// The energy is even in the displacement to second order, so both signs descend; they can still
/// end in different minima, and the lower of the two starting energies is the one pursued.
fn follow(
    problem: &Problem,
    s: &Solution,
    mode: &[Matrix],
    controls: &Controls,
) -> Result<Option<Solution>> {
    let nao = problem.nao;
    let largest = mode
        .iter()
        .flat_map(|m| m.as_slice())
        .fold(0.0_f64, |a, v| a.max(v.abs()));
    if largest <= 0.0 {
        return Ok(None);
    }
    let mut trials: Vec<(f64, Vec<(Matrix, Matrix)>)> = Vec::new();
    for angle in FAR.into_iter().chain(NEAR) {
        // Closer by only where the well is too narrow to be met further out.
        if NEAR[0] == angle && trials.iter().any(|t| t.0 < s.energy) {
            break;
        }
        let mut spaces = Vec::new();
        for (c, x) in mode.iter().enumerate() {
            let no = problem.n_occ[c];
            let o = Orbitals {
                occ: columns(&s.coeff[c], 0, no),
                vir: columns(&s.coeff[c], no, nao),
                eps_occ: Vec::new(),
                eps_vir: Vec::new(),
                gradient: Matrix::zeros(0, 0),
            };
            let mut y = x.clone();
            for v in y.as_mut_slice() {
                *v *= angle / largest;
            }
            spaces.push(o.rotated(&y)?);
        }
        let p: Vec<Matrix> = spaces
            .iter()
            .map(|(occ, _)| occupied_density(occ, problem.weight))
            .collect();
        let f = (problem.fock)(&p)?;
        let e = problem.energy(&p, &f)?;
        if e.is_finite() {
            trials.push((e, spaces));
        }
    }
    trials.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (e, spaces) in trials {
        if e >= s.energy {
            break;
        }
        let next = minimize_from(problem, spaces, controls)?;
        if next.converged && next.energy < s.energy - 1.0e-7 {
            return Ok(Some(next));
        }
    }
    Ok(None)
}

/// The extrapolation history of one run, spin channels stacked.
struct History {
    /// How many passes are kept.
    depth: usize,
    nc: usize,
    nao: usize,
    focks: Vec<Vec<f64>>,
    errors: Vec<Vec<f64>>,
    densities: Vec<Vec<f64>>,
    /// Only A-DIIS reads the densities. Keeping them for the others was a third of the memory
    /// for nothing.
    keep_densities: bool,
}

impl History {
    fn new(nc: usize, nao: usize, keep_densities: bool, depth: usize) -> Self {
        Self {
            depth,
            nc,
            nao,
            focks: Vec::new(),
            errors: Vec::new(),
            densities: Vec::new(),
            keep_densities,
        }
    }

    fn push(&mut self, p: &[Matrix], f: &[Matrix], e: &[Matrix]) {
        self.focks.push(Tri::Symmetric.pack_all(f));
        self.errors.push(Tri::Antisymmetric.pack_all(e));
        if self.keep_densities {
            self.densities.push(Tri::Symmetric.pack_all(p));
        }
        if self.focks.len() > self.depth {
            self.focks.remove(0);
            self.errors.remove(0);
            if self.keep_densities {
                self.densities.remove(0);
            }
        }
    }

    /// CDIIS: coefficients from the errors, applied to the Focks. Also returns `Σ|c_i|` for the
    /// debug trace.
    ///
    /// # A `Σ|c_i|` bound was tried here, and removed
    ///
    /// The periodic solver caps the weight at 40 (`pbc::scf::MAX_DIIS_WEIGHT`) and this one does
    /// not. Refusing an over-weight step costs the acceleration outright — formaldehyde went from
    /// 11 iterations to 23 — and shrinking the window instead left a diamond supercell, whose
    /// error vectors are near-dependent in *every* window near convergence, stuck at 1e-5 eV. A
    /// large weight is a symptom of a near-dependent history, which near convergence is the
    /// normal state of affairs.
    fn cdiis(&self) -> Option<(Vec<Matrix>, f64)> {
        let coeffs = diis_coeffs_packed(&self.errors, self.nao)?;
        // The last entry of the bordered solution is the Lagrange multiplier.
        let weight: f64 = coeffs.iter().take(self.focks.len()).map(|c| c.abs()).sum();
        weight.is_finite().then(|| {
            (
                combine_packed(&self.focks, &coeffs, Tri::Symmetric, self.nao, self.nc),
                weight,
            )
        })
    }

    /// A-DIIS (Hu & Yang 2010), with the density and Fock differences expanded through their
    /// Gram matrix.
    fn adiis(&self) -> Option<Vec<Matrix>> {
        let m = self.densities.len();
        if m < 2 {
            return None;
        }
        use rayon::prelude::*;
        let last = m - 1;
        let gram: Vec<Vec<f64>> = self
            .densities
            .par_iter()
            .map(|di| {
                self.focks
                    .iter()
                    .map(|fj| Tri::Symmetric.dot(di, fj, self.nao))
                    .collect()
            })
            .collect();
        let d: Vec<f64> = (0..m).map(|i| gram[i][last] - gram[last][last]).collect();
        let s: Vec<Vec<f64>> = (0..m)
            .map(|i| {
                (0..m)
                    .map(|j| gram[i][j] - gram[i][last] - gram[last][j] + gram[last][last])
                    .collect()
            })
            .collect();
        let c = solve_adiis_simplex(&d, &s);
        Some(combine_packed(
            &self.focks,
            &c,
            Tri::Symmetric,
            self.nao,
            self.nc,
        ))
    }
}

/// Build a density `P = w Σ_{k<n_occ} c_k c_kᵀ` from MO coefficients (`w` = 2 for RHF, 1 for UHF).
///
/// Written as one `C_occ · C_occᵀ` product rather than the obvious triple loop. `Matrix` is
/// row-major, so accumulating over MO index `k` innermost walks memory with a stride of
/// `nao` — on a 798-AO system that is a cache miss per multiply, and profiling put this
/// single function at 6.1 s of a 9 s single point, well ahead of the Fock build (0.6 s) and
/// the eigendecomposition (1.3 s).
fn density_from_coeff(c: &Matrix, n_occ: usize, weight: f64) -> Matrix {
    let nao = c.rows;
    if n_occ == 0 || nao == 0 {
        return Matrix::zeros(nao, nao);
    }
    // Copy out the occupied columns so the product is over a compact block.
    let mut occ = Matrix::zeros(nao, n_occ);
    for mu in 0..nao {
        for k in 0..n_occ {
            occ[(mu, k)] = c[(mu, k)];
        }
    }
    // Transpose-free: materializing `occᵀ` is another `nao × n_occ` allocation and copy, and at
    // 1602 AOs that is 14 MB built and thrown away on every SCF iteration.
    let mut p = occ.matmul_transpose(&occ);
    if weight != 1.0 {
        for x in p.as_mut_slice() {
            *x *= weight;
        }
    }
    p
}

/// DIIS error `[F, P] = FP − PF`.
///
/// Both operands are symmetric, so `PF = (FP)ᵀ` and one matrix product suffices: the second
/// was recomputing a transpose the hard way, at O(nao³). NDDO's orthonormal AO basis is what
/// makes this the plain commutator — there is no `S` to sandwich.
fn commutator(f: &Matrix, p: &Matrix) -> Matrix {
    let mut e = f.matmul(p);
    let n = e.rows;
    debug_assert_eq!(n, e.cols);
    for i in 0..n {
        for j in (i + 1)..n {
            let (a, b) = (e[(i, j)], e[(j, i)]);
            e[(i, j)] = a - b;
            e[(j, i)] = b - a;
        }
        e[(i, i)] = 0.0;
    }
    e
}

fn rms_diff(a: &Matrix, b: &Matrix) -> f64 {
    let n = a.as_slice().len().max(1);
    (a.as_slice()
        .iter()
        .zip(b.as_slice())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        / n as f64)
        .sqrt()
}

/// A DIIS history entry stored as a packed triangle.
///
/// # Why this is not a `Vec<Matrix>`
///
/// The fixed-point loop keeps three depth-8 histories — Fock, commutator error, density — and at 1602 AOs
/// (an 801-atom water cluster) twenty-four dense `nao²` matrices are **492 MB**, against a
/// measured 877 MB peak for the whole calculation. It was the single largest term, and more than
/// half of it was redundant: every matrix in all three histories is either symmetric or
/// antisymmetric, so one triangle determines the other.
///
/// `F` and `P` are symmetric. The error `[F, P] = FP − PF` is **anti**symmetric — its transpose
/// is `PF − FP` — so its diagonal is identically zero and only the *strict* triangle is stored.
/// Nothing is approximated by any of this.
///
/// Packing halves the history exactly; gating the density history on the accelerator that
/// actually reads it (`AdiisCdiis`) removes a third of what remains.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tri {
    /// Upper triangle including the diagonal, `n(n+1)/2` entries.
    Symmetric,
    /// Strict upper triangle, `n(n−1)/2` entries; the diagonal is known to be zero.
    Antisymmetric,
}

impl Tri {
    pub(crate) fn len(self, n: usize) -> usize {
        match self {
            Tri::Symmetric => n * (n + 1) / 2,
            Tri::Antisymmetric => n * (n - 1) / 2,
        }
    }

    /// Pack the upper triangle of `m` row by row.
    pub(crate) fn pack(self, m: &Matrix) -> Vec<f64> {
        let n = m.rows;
        let mut out = Vec::with_capacity(self.len(n));
        for i in 0..n {
            let start = if self == Tri::Symmetric { i } else { i + 1 };
            for j in start..n {
                out.push(m[(i, j)]);
            }
        }
        out
    }

    /// Several matrices of one size, packed end to end.
    fn pack_all(self, ms: &[Matrix]) -> Vec<f64> {
        ms.iter().flat_map(|m| self.pack(m)).collect()
    }

    /// Rebuild the full matrix, mirroring with the sign this symmetry implies.
    pub(crate) fn unpack(self, packed: &[f64], n: usize) -> Matrix {
        let mut out = Matrix::zeros(n, n);
        let mut k = 0;
        for i in 0..n {
            let start = if self == Tri::Symmetric { i } else { i + 1 };
            for j in start..n {
                let v = packed[k];
                k += 1;
                out[(i, j)] = v;
                if i != j {
                    out[(j, i)] = if self == Tri::Symmetric { v } else { -v };
                }
            }
        }
        out
    }

    /// The full-matrix Frobenius product `Σ_ij A_ij B_ij` from the packed triangles.
    ///
    /// Off-diagonal entries stand for two elements of the full matrix, and for an antisymmetric
    /// pair `A_ji B_ji = (−A_ij)(−B_ij) = A_ij B_ij`, so the multiplicity is `2` in both cases.
    /// Only the diagonal, present for `Symmetric` only, counts once. Entries packed by
    /// [`Tri::pack_all`] are handled block by block.
    fn dot(self, a: &[f64], b: &[f64], n: usize) -> f64 {
        let mut acc = 0.0;
        match self {
            Tri::Antisymmetric => {
                for (x, y) in a.iter().zip(b) {
                    acc += x * y;
                }
                2.0 * acc
            }
            Tri::Symmetric => {
                let mut diag = 0.0;
                let mut k = 0;
                while k < a.len() {
                    for i in 0..n {
                        diag += a[k] * b[k]; // (i, i) is first in each row
                        k += 1;
                        for _ in (i + 1)..n {
                            acc += a[k] * b[k];
                            k += 1;
                        }
                    }
                }
                2.0 * acc + diag
            }
        }
    }
}

/// `Σ_i c_i H_i` over packed entries, unpacked once at the end into `channels` matrices.
fn combine_packed(
    history: &[Vec<f64>],
    coeffs: &[f64],
    tri: Tri,
    n: usize,
    channels: usize,
) -> Vec<Matrix> {
    let len = tri.len(n);
    let mut acc = vec![0.0; len * channels];
    for (h, ci) in history.iter().zip(coeffs) {
        for (o, v) in acc.iter_mut().zip(h) {
            *o += ci * v;
        }
    }
    (0..channels)
        .map(|c| tri.unpack(&acc[c * len..(c + 1) * len], n))
        .collect()
}

/// Pulay DIIS coefficients from packed error vectors.
fn diis_coeffs_packed(es: &[Vec<f64>], n: usize) -> Option<Vec<f64>> {
    let m = es.len();
    if m < 2 {
        return None;
    }
    let dim = m + 1;
    let mut b = Matrix::zeros(dim, dim);
    for i in 0..m {
        for j in 0..m {
            b[(i, j)] = Tri::Antisymmetric.dot(&es[i], &es[j], n);
        }
        b[(i, m)] = -1.0;
        b[(m, i)] = -1.0;
    }
    // Scale the error block to order one. The coefficients do not change, but the singularity
    // guard in the solver below is an absolute one, and squared errors of a nearly converged run
    // all lie beneath it: unscaled, the extrapolation switched itself off just before the end.
    let scale = (0..m).fold(0.0_f64, |s, i| s.max(b[(i, i)]));
    // A NaN is not finite, so it ends here too.
    if scale <= 0.0 || !scale.is_finite() {
        return None;
    }
    for i in 0..m {
        for j in 0..m {
            b[(i, j)] /= scale;
        }
    }
    let mut rhs = vec![0.0; dim];
    rhs[m] = -1.0;
    // The DIIS matrix (a small bordered saddle-point system) becomes singular near convergence
    // when the error vectors turn linearly dependent. A pivot-guarded Gaussian elimination
    // returns `None` there so the caller falls back to the plain Fock — faer's LU instead
    // returns a degenerate solution that derails DIIS. The heavy O(n³) eigendecomposition still
    // uses faer; only this tiny solve is bespoke.
    solve_bordered_small(&b, &rhs)
}

/// Trace the SCF iteration when `PM3_SCF_DEBUG` is set: energy, both convergence measures, the
/// commutator norm, the HOMO–LUMO gap and the DIIS step weight.
///
/// The gap and the weight are there because they are what distinguish the two ways an SCF fails.
/// A gap that collapses means the occupied set can swap identity between iterations under sharp
/// aufbau filling; a weight that runs away means the extrapolation has left the span its
/// residuals resolve. Both look identical from the outside — a residual that stops falling — and
/// they call for different remedies.
fn scf_debug() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PM3_SCF_DEBUG").is_some())
}

/// Gaussian elimination with partial pivoting for the small DIIS system; returns `None`
/// if the matrix is (near-)singular.
pub(crate) fn solve_bordered_small(a: &Matrix, b: &[f64]) -> Option<Vec<f64>> {
    let n = a.rows;
    let mut m = a.clone();
    let mut rhs = b.to_vec();
    for col in 0..n {
        let mut pivot = col;
        let mut best = m[(col, col)].abs();
        for row in (col + 1)..n {
            let v = m[(row, col)].abs();
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if best < 1.0e-12 {
            return None;
        }
        if pivot != col {
            for j in 0..n {
                let t = m[(col, j)];
                m[(col, j)] = m[(pivot, j)];
                m[(pivot, j)] = t;
            }
            rhs.swap(col, pivot);
        }
        for row in (col + 1)..n {
            let factor = m[(row, col)] / m[(col, col)];
            if factor == 0.0 {
                continue;
            }
            for j in col..n {
                let v = m[(col, j)];
                m[(row, j)] -= factor * v;
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    let mut x = vec![0.0; n];
    for col in (0..n).rev() {
        let mut sum = rhs[col];
        for j in (col + 1)..n {
            sum -= m[(col, j)] * x[j];
        }
        x[col] = sum / m[(col, col)];
    }
    Some(x)
}

/// Projected-gradient minimization of the A-DIIS quadratic on the probability simplex.
pub(crate) fn solve_adiis_simplex(d: &[f64], s: &[Vec<f64>]) -> Vec<f64> {
    let n = d.len();
    // Lipschitz estimate for the step size from (S + Sᵀ).
    let mut l: f64 = 1.0e-12;
    for i in 0..n {
        let mut row = 0.0;
        for j in 0..n {
            row += (s[i][j] + s[j][i]).abs();
        }
        l = l.max(row);
    }
    let lr = 1.0 / l;
    // Start from the latest point (all weight on the newest Fock/density).
    let mut c = vec![0.0; n];
    c[n - 1] = 1.0;
    for _ in 0..400 {
        // grad_k = 2 d_k + Σ_j (s_kj + s_jk) c_j
        let mut g = vec![0.0; n];
        for k in 0..n {
            let mut acc = 2.0 * d[k];
            for j in 0..n {
                acc += (s[k][j] + s[j][k]) * c[j];
            }
            g[k] = acc;
        }
        let trial: Vec<f64> = (0..n).map(|i| c[i] - lr * g[i]).collect();
        let proj = simplex_project(&trial);
        let mut delta = 0.0;
        for i in 0..n {
            delta += (proj[i] - c[i]).abs();
        }
        c = proj;
        if delta < 1.0e-12 {
            break;
        }
    }
    c
}

/// Euclidean projection of `v` onto the probability simplex `{c ≥ 0, Σc = 1}`.
///
/// Duchi *et al.*'s algorithm: sort descending, walk the prefix sums, and keep the threshold from
/// the last index where `u_j` still exceeds it. That index (`ρ` in the paper) is not needed once
/// the threshold is known, so only the threshold is carried.
fn simplex_project(v: &[f64]) -> Vec<f64> {
    let mut u = v.to_vec();
    // `total_cmp` rather than `partial_cmp(..).unwrap_or(Equal)`: it is a total order on every
    // `f64` including NaN, so a NaN cannot make the sort inconsistent — which for `sort_by` is a
    // contract violation, not merely an odd ordering.
    u.sort_by(|a, b| b.total_cmp(a));
    let mut css = 0.0;
    let mut theta = 0.0;
    for (j, &uj) in u.iter().enumerate() {
        css += uj;
        let t = (css - 1.0) / (j as f64 + 1.0);
        if uj - t > 0.0 {
            theta = t;
        }
    }
    v.iter().map(|&vi| (vi - theta).max(0.0)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seeded(n: usize, seed: u64) -> Matrix {
        let mut m = Matrix::zeros(n, n);
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        for v in m.as_mut_slice() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *v = ((s >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
        }
        m
    }

    /// The packed DIIS history must lose nothing.
    ///
    /// Halving the history's memory rests on two claims: that `F` and `P` are symmetric, and
    /// that `[F, P]` is antisymmetric *with a zero diagonal* — the packing drops that diagonal
    /// outright, so if `commutator` ever stopped zeroing it (`scf.rs`'s `e[(i, i)] = 0.0`) the
    /// DIIS error would silently lose a term. This checks the round trip and the Frobenius
    /// product against the dense original, which is what the extrapolation actually consumes.
    /// Eigenvectors that touch nothing else, with the smallest diagonal elements, and beside them a
    /// block whose response pushes one value below zero: a radical next to a distant ion.
    #[test]
    fn a_soft_mode_hides_behind_no_charge_transfer() {
        let (dark, soft, n) = (12, 30, 42);
        let diag: Vec<f64> = (0..n)
            .map(|i| if i < dark { 2.0 } else { 9.0 } + 0.05 * i as f64)
            .collect();
        for depth in [9.6, 10.4] {
            let apply = |x: &[f64]| -> Result<Vec<f64>> {
                let mean = x[dark..].iter().sum::<f64>() / soft as f64;
                let y = x.iter().zip(&diag).enumerate();
                Ok(y.map(|(i, (x, d))| {
                    if i < dark {
                        x * d
                    } else {
                        x * d - depth * mean
                    }
                })
                .collect())
            };
            let mut dense = Matrix::zeros(n, n);
            for j in 0..n {
                let mut unit = vec![0.0; n];
                unit[j] = 1.0;
                for (i, v) in apply(&unit).unwrap().into_iter().enumerate() {
                    dense[(i, j)] = v;
                }
            }
            let lowest = symmetric_eigen(&dense).unwrap().0[0];
            let found = lowest_mode(&diag, true, apply).unwrap();
            assert_eq!(found.is_some(), lowest < 0.0, "{lowest}");
            if let Some((value, _)) = found {
                assert!(
                    (value - lowest).abs() < 0.1 * lowest.abs(),
                    "{value} {lowest}"
                );
            }
        }
    }

    #[test]
    fn packing_a_diis_history_preserves_it_exactly() {
        let n = 9;
        // Symmetric operands, as F and P are.
        let raw = seeded(n, 5);
        let mut f = Matrix::zeros(n, n);
        let mut p = Matrix::zeros(n, n);
        let raw2 = seeded(n, 9);
        for i in 0..n {
            for j in 0..n {
                f[(i, j)] = raw[(i, j)] + raw[(j, i)];
                p[(i, j)] = raw2[(i, j)] + raw2[(j, i)];
            }
        }

        for m in [&f, &p] {
            let packed = Tri::Symmetric.pack(m);
            assert_eq!(packed.len(), Tri::Symmetric.len(n));
            let back = Tri::Symmetric.unpack(&packed, n);
            assert_eq!(&back, m, "symmetric round trip");
        }

        let e1 = commutator(&f, &p);
        let e2 = commutator(&p, &f);
        for e in [&e1, &e2] {
            for i in 0..n {
                assert_eq!(e[(i, i)], 0.0, "the commutator diagonal must be zero");
            }
            let packed = Tri::Antisymmetric.pack(e);
            assert_eq!(packed.len(), Tri::Antisymmetric.len(n));
            assert_eq!(&Tri::Antisymmetric.unpack(&packed, n), e, "anti round trip");
        }

        // The quantity DIIS actually forms: <e_i, e_j> and <D_i, F_j> over the full matrices.
        let (pe1, pe2) = (Tri::Antisymmetric.pack(&e1), Tri::Antisymmetric.pack(&e2));
        let want = e1.frobenius_dot(&e2);
        let got = Tri::Antisymmetric.dot(&pe1, &pe2, n);
        assert!(
            (want - got).abs() < 1.0e-12 * want.abs().max(1.0),
            "antisymmetric Frobenius product {got} against {want}"
        );

        let (pf, pp) = (Tri::Symmetric.pack(&f), Tri::Symmetric.pack(&p));
        let want = f.frobenius_dot(&p);
        let got = Tri::Symmetric.dot(&pf, &pp, n);
        assert!(
            (want - got).abs() < 1.0e-12 * want.abs().max(1.0),
            "symmetric Frobenius product {got} against {want}"
        );
    }
}
