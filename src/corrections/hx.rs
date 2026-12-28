// SPDX-License-Identifier: GPL-3.0-or-later

//! Halogen-bond correction (the "X" of PM3-D3H4X), using the published
//! D3H4X correction form and MOPAC `corrections/disp_DnX.F90` parameters.
//!
//! `E_X = Σ_{X, A} a_X[X,A]·exp(b_X[X,A]·R_XA)` over halogen atoms
//! `X ∈ {Cl, Br, I}` and acceptor atoms `A ∈ {N, O, S}` (Å, kcal/mol).
//!
//! PROVENANCE: the form is that of J. Řezáč, P. Hobza, *Chem. Phys. Lett.* **506**, 286 (2011),
//! the parameters those of P. S. Brahmkshatriya et al., *Curr. Comput. Aided Drug Des.* **9**, 118
//! (2013), via MOPAC (Apache-2.0). See THIRD_PARTY_NOTICES.md.

use super::dist_g;
use crate::constants::{BOHR_TO_ANGSTROM, KCAL_TO_EV};
use crate::dual::Scalar;
use crate::system::Molecule;

/// Halogen index (Cl=0, Br=1, I=2) or `None`.
fn halogen_index(z: u8) -> Option<usize> {
    match z {
        17 => Some(0),
        35 => Some(1),
        53 => Some(2),
        _ => None,
    }
}

/// Acceptor index (N=0, O=1, S=2) or `None`.
fn acceptor_index(z: u8) -> Option<usize> {
    match z {
        7 => Some(0),
        8 => Some(1),
        16 => Some(2),
        _ => None,
    }
}

// a_X[halogen][acceptor] (kcal/mol) and b_X[halogen][acceptor] (Å⁻¹),
// The "D3H4X" set of disp_DnX.F90, which is table 2 of Brahmkshatriya et al. The other set there
// belongs to PM6-DH2X, whose dispersion is a different one. S entries present only for I.
const A_X: [[f64; 3]; 3] = [
    [1.049e12, 1.871e9, 0.0],    // Cl - N, Cl - O, Cl - S
    [5.560e4, 2.160e4, 0.0],     // Br - N, Br - O, Br - S
    [5.237e8, 2.436e6, 1.051e6], // I - N, I - O, I - S
];
const B_X: [[f64; 3]; 3] = [
    [-9.95, -7.44, 0.0],
    [-3.04, -3.30, 0.0],
    [-6.77, -4.71, -3.82],
];

/// Halogen-bond correction energy (eV), f64 entry point.
pub fn hx_energy(mol: &Molecule) -> f64 {
    let (numbers, pos) = super::geometry_f64(mol);
    hx_energy_g::<f64>(&numbers, &pos)
}

/// Halogen-bond correction energy (eV), generic over the scalar.
pub fn hx_energy_g<S: Scalar>(numbers: &[u8], pos: &[[S; 3]]) -> S {
    hx_energy_cluster_g(numbers, pos, numbers.len())
}

/// Two atoms bonded to a third are not further apart than this (Å).
const WIDEST_ANGLE: f64 = 7.0;

/// 1 for a covalent bond, 0 beyond it, with a smooth passage between 1.20 and 1.35 times the sum of
/// the covalent radii. The Cl–N bond of nitrosyl chloride is as long as 1.14 times that sum, and the
/// shortest contacts I···N of strong halogen bonds about 1.3 times.
///
/// The exponential of this correction was fitted to contacts between molecules. At the length of a
/// bond it is worth thousands of kcal/mol (HOCl +3576), and it has nothing to correct there.
fn bonded_g<S: Scalar>(numbers: &[u8], pos: &[[S; 3]], i: usize, j: usize) -> S {
    let sum = super::h4::covalent_radius(numbers[i]) + super::h4::covalent_radius(numbers[j]);
    let (on, off) = (1.20 * sum, 1.35 * sum);
    let r = dist_g(&pos[j], &pos[i]) * BOHR_TO_ANGSTROM;
    if r.val() >= off {
        return S::cst(0.0);
    }
    if r.val() <= on {
        return S::cst(1.0);
    }
    let x = (r - on) / (off - on);
    S::cst(1.0) - (x.powi(7) * -20.0 + x.powi(6) * 70.0 + x.powi(5) * -84.0 + x.powi(4) * 35.0)
}

/// The most that one contact is raised by (kcal/mol).
const HIGHEST: f64 = 25.0;

/// The exponential, levelled off at [`HIGHEST`]. At contacts it is itself, to 1e-3 of the 12 kcal/mol
/// of a strong halogen bond. Between those and a bond, where there is nothing that it was fitted to,
/// it would else be a wall of hundreds of kcal/mol on the way from one to the other.
fn levelled<S: Scalar>(e: S) -> S {
    let x = e / HIGHEST;
    e / (x.powi(8) + 1.0).sqrt().sqrt().sqrt()
}

/// Halogen-bond correction over an image-expanded cluster, generic over the scalar.
///
/// `n_cell` is how many leading entries belong to the reference cell. The term is *directed* —
/// halogen `i` donating to acceptor `j` is not the same as the reverse, and the parameter table
/// `A_X`/`B_X` is asymmetric — so each ordered pair has exactly one halogen, and assigning the
/// pair to the cell that halogen sits in counts every crystal-distinct pair once with no
/// fractional weight. With `n_cell = numbers.len()` this is the molecular sum unchanged.
pub fn hx_energy_cluster_g<S: Scalar>(numbers: &[u8], pos: &[[S; 3]], n_cell: usize) -> S {
    let n = numbers.len();
    let mut sum_kcal = S::cst(0.0);
    for i in 0..n_cell {
        for j in 0..n {
            if i == j {
                continue;
            }
            let (Some(x), Some(a)) = (halogen_index(numbers[i]), acceptor_index(numbers[j])) else {
                continue;
            };
            let a_x = A_X[x][a];
            if a_x == 0.0 {
                continue;
            }
            let rab = dist_g(&pos[j], &pos[i]) * BOHR_TO_ANGSTROM;
            if rab.val() > 8.0 {
                continue;
            }
            // Only for contacts between molecules: neither a bond nor the two ends of an angle.
            let mut free = S::cst(1.0) - bonded_g(numbers, pos, i, j);
            if rab.val() < WIDEST_ANGLE {
                for k in (0..n).filter(|&k| k != i && k != j) {
                    let near = bonded_g(numbers, pos, i, k);
                    if near.val() > 0.0 {
                        free = free * (S::cst(1.0) - near * bonded_g(numbers, pos, k, j));
                    }
                }
            }
            if free.val() == 0.0 {
                continue;
            }
            sum_kcal = sum_kcal + levelled((rab * B_X[x][a]).exp() * a_x) * free;
        }
    }
    sum_kcal * KCAL_TO_EV
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_halogen_no_correction() {
        let mol = Molecule::from_xyz_str("2\nh2\nH 0 0 0\nH 0 0 0.74\n", 0.0).unwrap();
        assert_eq!(hx_energy(&mol), 0.0);
    }

    #[test]
    fn halogen_acceptor_pair_is_small_and_finite() {
        // Cl···N at ~3 Å: a small short-range repulsive correction that
        // reshapes PM3's halogen-bond potential (a_X·exp(b_X·R), a_X > 0).
        let mol = Molecule::from_xyz_str("2\ncln\nCl 0 0 0\nN 0 0 3.0\n", 0.0).unwrap();
        let e = hx_energy(&mol);
        assert!(
            e.is_finite() && e.abs() < 0.5 && e > 0.0,
            "Cl-N X energy {e} eV"
        );
        // The correction decays with distance.
        let far = Molecule::from_xyz_str("2\ncln\nCl 0 0 0\nN 0 0 5.0\n", 0.0).unwrap();
        assert!(hx_energy(&far) < e, "X correction must decay with distance");
    }
}
