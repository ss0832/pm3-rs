// SPDX-License-Identifier: GPL-3.0-or-later

//! Random starting densities that belong to the molecule, not to how it was written down.
//!
//! The search for the lowest SCF state starts over from scrambled densities. Noise laid over the
//! density matrix as it stands is another noise when the atoms are listed in another order or the
//! molecule is turned, and once in thirty times that led a radical with many states into a different
//! one. So the noise is drawn in an order of the atoms and along axes that follow from the distances
//! between them, and carried over from there.

use crate::basis::Basis;
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::params::{Pm3Element, Pm3Parameters};
use crate::system::Molecule;

/// Distances (Bohr) and sums over them closer than this are the same.
const SAME: f64 = 1.0e-7;
/// An atom this close (Bohr) to a line or a plane is on it.
const FLAT: f64 = 1.0e-4;

/// The orders in which three p orbitals can be filled.
pub(crate) const TURNS: usize = 6;
const ORDERS: [[usize; 3]; TURNS] = [
    [0, 1, 2],
    [1, 2, 0],
    [2, 0, 1],
    [0, 2, 1],
    [2, 1, 0],
    [1, 0, 2],
];

/// The order and the axes that the noise is drawn in.
pub(crate) struct Scrambler {
    /// First orbital and number of orbitals of each atom.
    blocks: Vec<(usize, usize)>,
    /// Whether the block is a real atom, and not the cap `Cb`, which is made to hold any charge.
    ordinary: Vec<bool>,
    /// The electrons in its s, p and d shell when it is neutral.
    valence: Vec<[f64; 3]>,
    /// Whether its s electrons would rather be in its p shell; see [`prefers_p`].
    p_first: Vec<bool>,
    /// Metals of the main groups and those of zinc's.
    metal: Vec<bool>,
    axes: [Vec3; 3],
}

/// Whether the element is a metal whose atoms take electrons from each other in a cluster.
fn is_metal(z: u8) -> bool {
    matches!(z, 3 | 4 | 11..=13 | 19 | 20 | 30..=32 | 37 | 38 | 48..=50 | 55 | 56 | 80..=83)
}

/// Whether an atom with these parameters has less energy with its s electrons in the p shell too.
///
/// In PM3 that is so for thallium: its lone atom, its halides and its cyanide have a state 6s⁰6pⁿ
/// up to 65 kcal/mol below the one that starts from 6s²6p¹. Both electrons have to go at once,
/// which no move of one electron does.
fn prefers_p(e: &Pm3Element) -> bool {
    if e.n_orb != 4 || e.occ_s != 2.0 || e.occ_p > 4.0 {
        return false;
    }
    // Averages over the p shell, without regard to how the spins couple.
    let pp = (e.g_pp + 4.0 * e.g_p2) / 5.0;
    let n = e.occ_p;
    let as_is = 2.0 * e.u_ss
        + n * e.u_pp
        + e.g_ss
        + 2.0 * n * (e.g_sp - 0.5 * e.h_sp)
        + 0.5 * n * (n - 1.0) * pp;
    let moved = (n + 2.0) * e.u_pp + 0.5 * (n + 2.0) * (n + 1.0) * pp;
    moved < as_is
}

/// Those of `among` for which `key` is smallest.
fn smallest(among: Vec<usize>, key: impl Fn(usize) -> f64) -> Vec<usize> {
    let least = among.iter().fold(f64::INFINITY, |m, &i| m.min(key(i)));
    let mut out = among;
    out.retain(|&i| key(i) <= least + SAME * least.abs().max(1.0));
    out
}

impl Scrambler {
    /// Whether an atom holds many more electrons than it has when it is neutral. No anion of the
    /// ordinary kind gets there: the double charge of an oxide ion is the most.
    pub fn overfull(&self, densities: &[Matrix]) -> bool {
        const TOO_MANY: f64 = 2.2;
        let mut atoms = self.blocks.iter().zip(&self.valence).zip(&self.ordinary);
        atoms.any(|((&(first, n), valence), &ordinary)| {
            let held: f64 = densities
                .iter()
                .flat_map(|p| (first..first + n).map(move |i| p[(i, i)]))
                .sum();
            ordinary && held - valence.iter().sum::<f64>() > TOO_MANY
        })
    }

    /// Where atoms are alike by symmetry any of them will do.
    pub fn new(molecule: &Molecule, basis: &Basis, params: &Pm3Parameters) -> Self {
        let n = molecule.atoms.len();
        let block = |i: usize| (basis.atom_offset[i], basis.atom_norb[i]);
        let lab = [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let between = |i: usize, j: usize| molecule.atoms[j].position - molecule.atoms[i].position;
        let surroundings: Vec<f64> = (0..n)
            .map(|i| {
                let from =
                    |j: usize| f64::from(molecule.atoms[j].z) / (1.0 + between(i, j).norm2());
                (0..n).map(from).sum()
            })
            .collect();
        let Some(&first) = smallest((0..n).collect(), |i| surroundings[i]).first() else {
            return Self {
                valence: Vec::new(),
                p_first: Vec::new(),
                metal: Vec::new(),
                blocks: Vec::new(),
                ordinary: Vec::new(),
                axes: lab,
            };
        };
        let from_first: Vec<Vec3> = (0..n).map(|i| between(first, i)).collect();
        let choose = |among: Vec<usize>| {
            let left = smallest(among, |i| surroundings[i]);
            smallest(left, |i| from_first[i].norm())
        };
        let mut axes = lab;
        let second = choose((0..n).filter(|&i| i != first).collect());
        let second = second.first().map(|&i| from_first[i]);
        if let Some(second) = second {
            let e1 = second.normalized();
            let beside = |v: Vec3| v - e1 * v.dot(e1);
            let off_line = (0..n)
                .filter(|&i| beside(from_first[i]).norm() > FLAT)
                .collect();
            let third = smallest(choose(off_line), |i| (from_first[i] - second).norm());
            let third = third.first().map(|&i| from_first[i]);
            let e2 = match third {
                Some(v) => beside(v).normalized(),
                // On a line nothing tells one side from another.
                None => {
                    let least = lab
                        .into_iter()
                        .min_by(|a, b| a.dot(e1).abs().total_cmp(&b.dot(e1).abs()));
                    beside(least.unwrap_or(lab[0])).normalized()
                }
            };
            let e3 = e1.cross(e2);
            // A mirror image is the same molecule.
            let above = |i: usize| from_first[i].dot(e3);
            let off_plane = (0..n).filter(|&i| above(i).abs() > FLAT).collect();
            let side = smallest(choose(off_plane), |i| (from_first[i] - second).norm());
            let sign = side.first().map_or(1.0, |&i| above(i).signum());
            axes = [e1, e2, e3 * sign];
        }
        let place =
            |i: usize| axes.map(|e| (from_first[i].dot(e) / FLAT + 0.271_828).floor() as i64);
        let electrons = |&i: &usize| {
            params
                .element(molecule.atoms[i].z)
                .map_or([0.0; 3], |e| [e.occ_s, e.occ_p, e.occ_d])
        };
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_cached_key(|&i| place(i));
        Self {
            blocks: order.iter().map(|&i| block(i)).collect(),
            ordinary: order.iter().map(|&i| molecule.atoms[i].z != 102).collect(),
            valence: order.iter().map(electrons).collect(),
            p_first: order
                .iter()
                .map(|&i| params.element(molecule.atoms[i].z).is_ok_and(prefers_p))
                .collect(),
            metal: order
                .iter()
                .map(|&i| is_metal(molecule.atoms[i].z))
                .collect(),
            axes,
        }
    }

    /// `guess` with other numbers of electrons on the metal atoms, from one fewer than when they are
    /// neutral to two more: in clusters of them M⁺M⁻ and M⁺M₂⁻ are as good a start as M₂, and lead
    /// elsewhere. `None` where there are not two of them.
    pub fn metals_charged(&self, guess: &[Matrix], seed: u64) -> Option<Vec<Matrix>> {
        if self.metal.iter().filter(|m| **m).count() < 2 {
            return None;
        }
        let share = 1.0 / guess.len() as f64;
        let mut bits = (seed + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut out = guess.to_vec();
        for (i, &(at, n)) in self.blocks.iter().enumerate() {
            if !self.metal[i] || n < 4 {
                continue;
            }
            bits = bits.rotate_left(23).wrapping_mul(0xD134_2543_DE82_EF95);
            let more = [-1.0, 0.0, 1.0, 2.0][(bits >> 40) as usize % 4];
            let electrons = self.valence[i].iter().sum::<f64>() + more;
            // Sodium with more electrons than it has as an atom keeps them all in its p shell.
            let s = if seed % 2 == 0 {
                electrons.min(2.0)
            } else {
                0.0
            };
            for p in &mut out {
                for k in at..at + 4 {
                    for l in at..at + 4 {
                        p[(k, l)] = 0.0;
                    }
                }
                p[(at, at)] = share * s;
                for k in at + 1..at + 4 {
                    p[(k, k)] = share * (electrons - s) / 3.0;
                }
            }
        }
        Some(self.scrambled(&out, seed, 0.1))
    }

    /// The densities with a fixed pseudo-random symmetric matrix added, or taken from the second
    /// one. An asymmetric start reaches states that keeping to the symmetry of the atoms hides.
    pub fn scrambled(&self, densities: &[Matrix], seed: u64, amplitude: f64) -> Vec<Matrix> {
        let noise = self.noise(densities[0].rows, seed, amplitude);
        let mut out = densities.to_vec();
        for (channel, p) in out.iter_mut().enumerate() {
            let sign = if channel == 0 { 1.0 } else { -1.0 };
            for (v, e) in p.as_mut_slice().iter_mut().zip(noise.as_slice()) {
                *v += sign * e;
            }
        }
        out
    }

    /// `guess` with the s electrons of the atoms that prefer it ([`prefers_p`]) in their p shell: of
    /// all of them, and of each alone. Empty where there is no such atom.
    pub fn with_s_in_p(&self, guess: &[Matrix]) -> Vec<Vec<Matrix>> {
        let atoms: Vec<usize> = (0..self.blocks.len())
            .filter(|&i| self.p_first[i])
            .collect();
        let mut choices = vec![atoms.clone()];
        if (2..=8).contains(&atoms.len()) {
            choices.extend(atoms.iter().map(|&i| vec![i]));
        }
        choices.retain(|c| !c.is_empty());
        choices
            .into_iter()
            .map(|chosen| {
                let mut start = guess.to_vec();
                for p in &mut start {
                    for &i in &chosen {
                        let at = self.blocks[i].0;
                        let share = p[(at, at)] / 3.0;
                        p[(at, at)] = 0.0;
                        for k in 1..4 {
                            p[(at + k, at + k)] += share;
                        }
                    }
                }
                start
            })
            .collect()
    }

    /// The density of separate atoms whose p orbitals are filled one after the other, not evenly: the
    /// `k`-th way to do so.
    ///
    /// A chain of equal atoms has bands of σ and π symmetry, and which of them are full makes for
    /// different states. An even start breaks no symmetry and has them all partly filled.
    pub fn atoms_filled_in_turn(&self, n: usize, k: usize) -> Matrix {
        let mut out = Matrix::zeros(n, n);
        for (which, &(at, m)) in self.blocks.iter().enumerate() {
            // Every atom alike in the first six, one the other way round than the next after that.
            let turn = ORDERS[(k + (k / TURNS) * which) % TURNS];
            let [s_shell, p_shell, d_shell] = self.valence[which];
            if m == 0 {
                continue;
            }
            out[(at, at)] = s_shell;
            if m >= 4 {
                let mut left = p_shell;
                for axis in turn {
                    let filled = left.clamp(0.0, 2.0);
                    left -= filled;
                    let e = self.axes[axis].to_array();
                    for i in 0..3 {
                        for j in 0..3 {
                            out[(at + 1 + i, at + 1 + j)] += filled * e[i] * e[j];
                        }
                    }
                }
            }
            if m >= 9 {
                let mut left = d_shell;
                let turned = turned_d(&self.axes);
                for step in 0..5 {
                    let filled = left.clamp(0.0, 2.0);
                    left -= filled;
                    let k = (step + turn[0] + 3 * usize::from(turn[1] < turn[2])) % 5;
                    for i in 0..5 {
                        for j in 0..5 {
                            out[(at + 4 + i, at + 4 + j)] += filled * turned[i][k] * turned[j][k];
                        }
                    }
                }
            }
        }
        out
    }

    fn noise(&self, n: usize, seed: u64, amplitude: f64) -> Matrix {
        let mut state =
            0x2545_F491_4F6C_DD1D_u64.wrapping_add(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let orbitals: Vec<usize> = self.blocks.iter().flat_map(|&(at, m)| at..at + m).collect();
        let mut noise = Matrix::zeros(n, n);
        for (k, &i) in orbitals.iter().enumerate() {
            for &j in &orbitals[..k + 1] {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let r = (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                noise[(i, j)] = amplitude * r;
                noise[(j, i)] = amplitude * r;
            }
        }
        // The p and d orbitals so far lie along `axes`: `T N Tᵀ`.
        let d_axes = turned_d(&self.axes);
        for _ in 0..2 {
            for &(at, m) in &self.blocks {
                if m < 4 {
                    continue;
                }
                for j in 0..n {
                    let along = [1, 2, 3].map(|k| noise[(at + k, j)]);
                    let turned =
                        self.axes[0] * along[0] + self.axes[1] * along[1] + self.axes[2] * along[2];
                    for (k, v) in turned.to_array().into_iter().enumerate() {
                        noise[(at + 1 + k, j)] = v;
                    }
                    if m < 9 {
                        continue;
                    }
                    let along: [f64; 5] = std::array::from_fn(|k| noise[(at + 4 + k, j)]);
                    for (k, row) in d_axes.iter().enumerate() {
                        noise[(at + 4 + k, j)] = row.iter().zip(&along).map(|(t, a)| t * a).sum();
                    }
                }
            }
            noise = noise.transpose();
        }
        noise
    }
}

/// The five d functions as symmetric traceless matrices, in the order of the basis: `x²−y²`, `xz`,
/// `z²`, `yz`, `xy`. Orthonormal in the Frobenius product.
fn d_forms() -> [[[f64; 3]; 3]; 5] {
    let h = 0.5_f64.sqrt();
    let t = (1.0_f64 / 6.0).sqrt();
    [
        [[h, 0.0, 0.0], [0.0, -h, 0.0], [0.0; 3]],
        [[0.0, 0.0, h], [0.0; 3], [h, 0.0, 0.0]],
        [[-t, 0.0, 0.0], [0.0, -t, 0.0], [0.0, 0.0, 2.0 * t]],
        [[0.0; 3], [0.0, 0.0, h], [0.0, h, 0.0]],
        [[0.0, h, 0.0], [h, 0.0, 0.0], [0.0; 3]],
    ]
}

/// `[μ][k]`: the d function `k` of the frame `axes` in terms of those of the molecule.
fn turned_d(axes: &[Vec3; 3]) -> [[f64; 5]; 5] {
    let t = axes.map(|e| e.to_array());
    let forms = d_forms();
    let mut out = [[0.0; 5]; 5];
    for (k, form) in forms.iter().enumerate() {
        // `Σ_ab e_a M_ab e_bᵀ`
        let mut turned = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                for i in 0..3 {
                    for j in 0..3 {
                        turned[i][j] += t[a][i] * form[a][b] * t[b][j];
                    }
                }
            }
        }
        for (mu, other) in forms.iter().enumerate() {
            for i in 0..3 {
                for j in 0..3 {
                    out[mu][k] += other[i][j] * turned[i][j];
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Mat3;
    use crate::params::Pm3Parameters;
    use crate::system::Atom;

    /// The noise of a molecule listed in another order, turned, mirrored and moved is its noise, so
    /// treated.
    #[test]
    fn the_noise_goes_with_the_molecule() {
        let atoms = [
            (8, [0.265, 1.0315, 1.2283]),
            (6, [1.5975, 0.1963, 0.9123]),
            (7, [0.0, 0.0, 0.0]),
            (1, [0.9781, -2.0786, 1.8427]),
            (17, [1.8769, 1.4519, 0.3676]),
        ]
        .map(|(z, x)| Atom {
            z,
            position: Vec3::new(x[0], x[1], x[2]) * 1.9,
        });
        let (c, s) = (0.6, 0.8);
        let turn = Mat3::from_columns(
            Vec3::new(c, s, 0.0),
            Vec3::new(-s * c, c * c, s),
            Vec3::new(s * s, -c * s, c),
        );
        let order = [3, 0, 4, 2, 1];
        let params = Pm3Parameters::standard().unwrap();
        for mirror in [1.0, -1.0] {
            let here = Molecule::new(atoms.to_vec());
            let there = Molecule::new(
                order
                    .iter()
                    .map(|&i| Atom {
                        z: atoms[i].z,
                        position: (turn.mul_vec(atoms[i].position) + Vec3::new(3.0, 1.0, -2.0))
                            * mirror,
                    })
                    .collect(),
            );
            let (a, b) = (
                Basis::build(&here, &params).unwrap(),
                Basis::build(&there, &params).unwrap(),
            );
            let p = Scrambler::new(&here, &a, &params).noise(a.nao, 3, 1.0);
            let q = Scrambler::new(&there, &b, &params).noise(b.nao, 3, 1.0);
            let d = turned_d(&[turn.row(0), turn.row(1), turn.row(2)]);
            // The `k`-th component of the turned orbital in terms of those here.
            let turned = |k: usize| -> [f64; 9] {
                let mut out = [0.0; 9];
                match k {
                    0 => out[0] = 1.0,
                    1..=3 => (0..3).for_each(|x| out[1 + x] = mirror * turn.col[x].get(k - 1)),
                    _ => (0..5).for_each(|m| out[4 + m] = d[m][k - 4]),
                }
                out
            };
            for (ia, &i) in order.iter().enumerate() {
                for (ja, &j) in order.iter().enumerate() {
                    for k in 0..b.atom_norb[ia] {
                        for l in 0..b.atom_norb[ja] {
                            let (u, v) = (turned(k), turned(l));
                            let mut expected = 0.0;
                            for m in 0..a.atom_norb[i] {
                                for o in 0..a.atom_norb[j] {
                                    expected += u[m]
                                        * v[o]
                                        * p[(a.atom_offset[i] + m, a.atom_offset[j] + o)];
                                }
                            }
                            let got = q[(b.atom_offset[ia] + k, b.atom_offset[ja] + l)];
                            assert!((got - expected).abs() < 1.0e-9, "{got} {expected}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_line_an_atom_and_a_symmetric_molecule_have_axes() {
        let params = Pm3Parameters::standard().unwrap();
        let at = |z, x: f64, y: f64| Atom {
            z,
            position: Vec3::new(x, y, 0.0),
        };
        for atoms in [
            vec![at(8, 1.0, 2.0)],
            vec![at(6, 0.0, 0.0), at(8, 2.0, 1.0), at(8, -2.0, -1.0)],
            vec![
                at(6, 2.0, 0.0),
                at(6, 0.0, 2.0),
                at(6, -2.0, 0.0),
                at(6, 0.0, -2.0),
            ],
        ] {
            let molecule = Molecule::new(atoms);
            let basis = Basis::build(&molecule, &params).unwrap();
            let s = Scrambler::new(&molecule, &basis, &params);
            for i in 0..3 {
                for j in 0..3 {
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!((s.axes[i].dot(s.axes[j]) - expected).abs() < 1.0e-12);
                }
            }
            assert_eq!(s.blocks.len(), molecule.atoms.len());
        }
    }
}
