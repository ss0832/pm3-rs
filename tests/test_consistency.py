# SPDX-License-Identifier: GPL-3.0-or-later
"""Things that must hold whatever the numbers are.

Two ways to the same quantity, the limits that a calculation has to reach, and refusals instead of
answers to another question.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

from pm3_rs import _native as raw
from pm3_rs import native

WATER = (np.array([8, 1, 1]), np.array([[0, 0, 0.12], [0, 0.76, -0.48], [0.02, -0.76, -0.47]]))
AMMONIUM_CHLORIDE = (
    np.array([7, 1, 1, 1, 1, 17]),
    np.array(
        [[0, 0, 0], [0.6, 0.6, 0.6], [-0.6, -0.6, 0.6], [-0.6, 0.6, -0.6], [0.6, -0.6, -0.6]]
        + [[1.93, 1.93, 1.93]]
    ),
)
FURAN = (
    np.array([8, 6, 6, 6, 6, 1, 1, 1, 1]),
    np.array(
        [
            [0, 0, 1.163339],
            [0, 1.0947, 0.348039],
            [0, -1.0947, 0.348039],
            [0, 0.7132, -0.962161],
            [0, -0.7132, -0.962161],
            [0, 2.049359, 0.851113],
            [0, -2.049359, 0.851113],
            [0, 1.370828, -1.819738],
            [0, -1.370828, -1.819738],
        ]
    ),
)


def energy(system, cell=None, **options):
    if cell is None:
        return native.single_point(*system, **options)["energy_ev"]
    return native.periodic_single_point(*system, np.asarray(cell, float), **options)["energy_ev"]


def rotation(seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


# ---- periodic systems ----


def test_a_small_cell_at_gamma_is_close_to_its_k_mesh():
    """Every image used to be charged for the density of the nearest one: this was 157 eV."""
    gamma = energy(WATER, np.diag([5.0, 5.1, 5.2]))
    mesh = energy(WATER, np.diag([5.0, 5.1, 5.2]), kpts=[3, 3, 3])
    assert abs(gamma - mesh) < 0.3


def test_the_energy_of_a_crystal_converges_with_the_mesh():
    per_mesh = [
        energy(AMMONIUM_CHLORIDE, np.eye(3) * 3.86, kpts=[n] * 3) for n in (2, 3, 4)
    ]
    assert abs(per_mesh[0] - per_mesh[2]) < 0.02
    assert abs(per_mesh[1] - per_mesh[2]) < 1e-3


@pytest.mark.parametrize("kpts", [None, [1, 1, 2]])
def test_a_molecule_in_a_large_cell_is_in_its_ground_state(kpts):
    """From separate atoms furan converges to a state 11.8 eV above its lowest."""
    assert energy(FURAN, np.eye(3) * 20, kpts=kpts) == pytest.approx(energy(FURAN), abs=2e-3)


def test_the_choice_of_lattice_vectors_does_not_matter():
    cell = np.diag([10.0, 5.0, 10.0])
    values = [
        energy(WATER, np.array(m) @ cell)
        for m in (np.eye(3), [[1, 0, 0], [3, 1, 0], [0, 0, 1]], [[1, 0, 0], [1, 1, 0], [1, -1, 1]])
    ]
    assert np.ptp(values) < 1e-7


@pytest.mark.parametrize("pbc", [[True] * 3, [True, False, False]])
def test_an_atom_written_down_many_cells_away_is_the_same_atom(pbc):
    far = WATER[1].copy()
    far[1, 0] += 200 * 9.6
    cell = np.eye(3) * 9.6
    near = energy(WATER, cell, pbc=pbc)
    assert energy((WATER[0], far), cell, pbc=pbc) == pytest.approx(near, abs=1e-8)


STRAINED = {
    "narrow": (WATER, [[3.4, 0, 0], [0.3, 3.6, 0], [0.2, 0.4, 3.8]], dict()),
    "slab": (WATER, [[4.8, 0, 0], [1, 4.9, 0], [0, 0, 15]], dict(pbc=[True, True, False])),
    "chain": (WATER, [[15, 0, 0], [0, 4.8, 0], [0, 0, 15]], dict(pbc=[False, True, False])),
    "ion": (
        (np.array([8, 1]), np.array([[0, 0, 0], [0.6, 0.75, 0]])),
        [[4.8, 0, 0], [0, 15, 0], [0, 0, 15]],
        dict(pbc=[True, False, False], charge=-1),
    ),
}


@pytest.mark.parametrize("name", STRAINED)
def test_forces_and_stress_are_derivatives_of_the_energy(name):
    """In cells that lie anyhow in space, one of them narrower than the range of the exchange."""
    (numbers, positions), cell, options = STRAINED[name]
    turn = rotation(3)
    positions, cell = positions @ turn.T, np.array(cell, float) @ turn.T
    f = native.periodic_forces(numbers, positions, cell, **options)
    h = 1e-3
    for axis in range(3):
        ends = []
        for sign in (1, -1):
            moved = positions.copy()
            moved[1, axis] += sign * h
            ends.append(energy((numbers, moved), cell, **options))
        slope = -(ends[0] - ends[1]) / (2 * h)
        assert f["forces_ev_per_angstrom"][1][axis] == pytest.approx(slope, abs=2e-4)

    along = cell[np.array(options.get("pbc", [True] * 3))]
    inside = along.T @ np.linalg.inv(along @ along.T) @ along
    strain = np.random.default_rng(1).normal(size=(3, 3))
    strain = inside @ (strain + strain.T) @ inside
    strain /= np.abs(strain).max()
    ends = []
    for sign in (1, -1):
        stretch = np.eye(3) + sign * 3e-4 * strain
        ends.append(energy((numbers, positions @ stretch), cell @ stretch, **options))
    s = f["stress_ev_per_angstrom3"]
    tensor = np.array([[s[0], s[5], s[4]], [s[5], s[1], s[3]], [s[4], s[3], s[2]]])
    measure = np.sqrt(np.linalg.det(along @ along.T))
    assert (tensor * strain).sum() * measure == pytest.approx(
        (ends[0] - ends[1]) / 6e-4, abs=2e-4
    )


def doubled(system, cell):
    numbers, positions = system
    return (
        np.tile(numbers, 2),
        np.concatenate([positions, positions + cell[0]]),
        np.diag([2.0, 1, 1]) @ cell,
    )


ROCK_SALT = ((np.array([12, 8]), np.array([[0, 0, 0], [2.2, 0, 0]])), np.array([[0, 2.2, 2.2], [2.2, 0, 2.2], [2.2, 2.2, 0]]))


@pytest.mark.parametrize(
    "system, cell, mesh",
    [
        (WATER, np.array([[8.5, 0, 0], [0.3, 8.6, 0], [0.2, 0.4, 8.8]]), [2, 1, 1]),
        (*ROCK_SALT, [2, 2, 2]),
    ],
)
def test_phonons_at_a_wavevector_are_those_of_the_supercell(system, cell, mesh):
    """MgO was off by 168 cm^-1: an atom's own images were left out of the perturbation."""
    folded = [
        native.phonons(*system, cell, q=[q, 0, 0], kpts=mesh)["frequencies_cm"] for q in (0, 0.5)
    ]
    numbers, positions, large = doubled(system, cell)
    whole = native.phonons(
        numbers, positions, large, q=[0, 0, 0], kpts=[mesh[0] // 2, *mesh[1:]]
    )["frequencies_cm"]
    assert np.sort(np.concatenate(folded)) == pytest.approx(np.sort(whole), abs=0.05)


def test_the_limit_of_small_wavevectors_is_the_longitudinal_one():
    cell = np.array([[8.5, 0, 0], [0.3, 8.6, 0], [0.2, 0.4, 8.8]])
    direction = np.linalg.inv(cell)[:, 1]
    near = native.phonons(*WATER, cell, q=[0, 2e-3, 0])["frequencies_cm"]
    limit = native.phonons(*WATER, cell, q=[0, 0, 0], lo_to_direction=direction)["frequencies_cm"]
    assert near[3:] == pytest.approx(limit[3:], abs=0.1)
    # The acoustic branches start at zero.
    assert np.abs(near[:3]).max() < 0.2
    with pytest.raises(ValueError, match="limit"):
        native.phonons(*WATER, cell, q=[0, 0.5, 0], lo_to_direction=direction)


@pytest.mark.parametrize("options", [dict(magnetization="fre"), dict(smearing_ev=-0.1), dict(smearing_ev=float("nan")), dict(method="pm3+mmok")])
def test_settings_that_a_periodic_calculation_cannot_follow_are_refused(options):
    with pytest.raises(ValueError):
        native.periodic_single_point(*WATER, np.eye(3) * 9, **options)


def test_a_free_magnetization_is_followed_at_gamma_too():
    fixed = energy(WATER, np.eye(3) * 9, multiplicity=3)
    free = energy(WATER, np.eye(3) * 9, multiplicity=3, magnetization="free")
    assert free < fixed - 1


def test_an_exchange_reaches_as_far_as_in_a_molecule():
    """It ended at 14 Bohr, and two lithium atoms 7.41 A apart jumped by 0.95 eV."""
    for r in (7.3, 7.5, 9.0):
        pair = ([3, 3], np.array([[0, 0, 0], [r, 0, 0]]))
        assert energy(pair, np.eye(3) * 60) == pytest.approx(energy(pair), abs=1e-4)


def zincblende(a):
    return np.array([[0, 0, 0], [a / 4] * 3]), a / 2 * (1 - np.eye(3))


def test_a_small_cell_has_its_lowest_state_on_a_mesh():
    """SiC ended in a state 0.2 eV above this one, with the charges the other way round."""
    positions, cell = zincblende(4.36)
    r = native.periodic_single_point([14, 6], positions, cell, kpts=[2, 2, 2])
    assert r["energy_ev"] < -191.08
    assert r["charges"][0] > 1


MAGNESIA = (
    [12] * 4 + [8] * 4,
    4.21
    * np.array(
        [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]
        + [[0.5, 0, 0], [0.5, 0.5, 0.5], [0, 0, 0.5], [0, 0.5, 0]]
    ),
)


@pytest.mark.parametrize(
    "system, edge", [(WATER, 8.5), (MAGNESIA, 4.21)], ids=["molecule", "crystal"]
)
def test_how_the_atoms_are_wrapped_does_not_change_a_response(system, edge):
    """The positions as written went into the dipole operator: 1.0165 became 2.37 for water."""
    numbers, positions = system
    found = []
    for x in (positions, np.mod(positions + 0.3, edge)):
        found.append(
            [
                native.born_charges(numbers, x, np.eye(3) * edge)["born_charges"],
                native.dielectric(numbers, x, np.eye(3) * edge)["epsilon"],
            ]
        )
    for a, b in zip(*found):
        assert np.array(a) == pytest.approx(np.array(b), abs=1e-6)
    if edge < 5:
        assert np.ptp(np.diag(found[0][1])) < 1e-6


def test_the_longitudinal_modes_of_a_crystal_are_those_of_a_small_wavevector():
    cell = np.eye(3) * 4.21
    limit = native.phonons(*MAGNESIA, cell, q=[0, 0, 0], lo_to_direction=[0, 1, 0])
    near = native.phonons(*MAGNESIA, cell, q=[5e-4, 0, 0])
    transverse = native.phonons(*MAGNESIA, cell, q=[0, 0, 0])
    a, b, c = (np.sort(x["frequencies_cm"]) for x in (limit, near, transverse))
    assert np.abs(a - b)[np.abs(a) > 1] == pytest.approx(0, abs=0.2)
    assert np.abs(a - c).max() > 10


def by_differences(numbers, positions, cell, h=2e-3, **options):
    """Phonon frequencies at q = 0 from the analytic forces."""
    masses = {1: 1.0079, 6: 12.011, 7: 14.0067}
    n = 3 * len(numbers)
    hessian = np.zeros((n, n))
    for j in range(n):
        ends = []
        for sign in (1, -1):
            moved = np.array(positions, float)
            moved[j // 3, j % 3] += sign * h
            f = native.periodic_forces(numbers, moved, cell, **options)
            ends.append(np.ravel(f["forces_ev_per_angstrom"]))
        hessian[j] = -(ends[0] - ends[1]) / (2 * h)
    m = np.repeat([masses[z] for z in numbers], 3)
    w = np.linalg.eigvalsh((hessian + hessian.T) / 2 / np.sqrt(np.outer(m, m)))
    return np.sign(w) * np.sqrt(np.abs(w)) * 521.4709


def test_phonons_follow_the_images_that_share_a_bond():
    """The shares of the exchange change with the distances; their derivatives were left out."""
    cell = np.diag([2.46, 12, 12])
    y = 0.33
    positions = [[0, y, 0], [1.32, -y, 0], [-0.1, y + 1.08, 0], [1.42, -y - 1.08, 0]]
    options = dict(pbc=[True, False, False], kpts=[3, 1, 1])
    expected = by_differences([6, 6, 1, 1], positions, cell, **options)
    got = native.phonons([6, 6, 1, 1], positions, cell, q=[0, 0, 0], **options)["frequencies_cm"]
    assert np.sort(got) == pytest.approx(expected, abs=1.0)
    with pytest.raises(ValueError, match="mesh"):
        native.phonons([6, 6, 1, 1], positions, cell, q=[0.2, 0, 0], **options)


def test_each_spin_has_its_own_gap_in_a_phonon_calculation():
    septet = ([7, 7], [[0, 0, 0], [0.4, 0.3, 0.98]])
    cell = np.eye(3) * 8
    expected = by_differences(*septet, cell, multiplicity=7)
    got = native.phonons(*septet, cell, q=[0, 0, 0], multiplicity=7)["frequencies_cm"]
    assert np.sort(got) == pytest.approx(expected, abs=1.0)


# ---- divide and conquer ----


def test_a_partition_sees_the_nearest_image():
    cell = np.eye(3) * 12.0
    inside = native.divide_and_conquer(*WATER, cell=cell)["energy_ev"]
    split = np.mod(WATER[1] + [11.8, 5, 5.2], 12)
    assert native.divide_and_conquer(WATER[0], split, cell=cell)["energy_ev"] == pytest.approx(
        inside, abs=1e-6
    )


@pytest.mark.parametrize("numbers, r, multiplicity", [([8, 1], 0.97, 2), ([16, 1], 1.35, 2), ([9, 9], 2.8, 1), ([7, 1], 1.04, 3)])
def test_one_subsystem_is_the_whole_calculation(numbers, r, multiplicity):
    positions = [[0, 0, 0], [0.3 * r, 0, r * np.sqrt(1 - 0.09)]]
    whole = native.single_point(numbers, positions, multiplicity=multiplicity)["energy_ev"]
    one = native.divide_and_conquer(
        numbers, positions, multiplicity=multiplicity, buffer_radius=50, smearing_ev=1e-3
    )
    assert one["energy_ev"] == pytest.approx(whole, abs=1e-4)


@pytest.mark.parametrize(
    "options",
    [
        dict(core_radius=float("nan")),
        dict(buffer_radius=float("nan")),
        dict(smearing_ev=-1.0),
        dict(long_range_cutoff=0.5),
        dict(long_range_cutoff=-1.0),
        dict(multiplicity=2),
        dict(charge=0.5),
    ],
)
def test_a_partition_that_makes_no_sense_is_refused(options):
    with pytest.raises(ValueError):
        native.divide_and_conquer(*WATER, **options)


# ---- molecules ----

FORMAMIDE = (
    np.array([8, 6, 7, 1, 1, 1]),
    np.array(
        [[1.2, 0.2, 0], [0, 0.4, 0], [-0.9, -0.6, 0.1]]
        + [[-0.4, 1.4, 0], [-0.6, -1.5, 0.4], [-1.9, -0.4, 0.1]]
    ),
)


def test_the_amide_correction_is_in_the_partitioned_energy():
    plain, with_it = (
        native.divide_and_conquer(*FORMAMIDE, method=m, buffer_radius=30)["energy_ev"]
        for m in ("pm3", "pm3+mmok")
    )
    whole = energy(FORMAMIDE, method="pm3+mmok") - energy(FORMAMIDE)
    assert whole > 1e-3
    assert with_it - plain == pytest.approx(whole, abs=1e-8)


@pytest.mark.parametrize(
    "numbers, positions, options",
    [
        ([1], [[0, 0, 0]], dict(charge=-1, multiplicity=3)),
        ([1, 1], [[0, 0, 0], [0, 0, 0.7]], dict(charge=-3, multiplicity=2)),
        ([1, 1], [[0, 0, 0], [0, 0, 0.7]], dict(charge=float("nan"))),
        ([1, 1], [[0, 0, 0], [0, 0, 0]], dict()),
        ([1, 1], [[0, 0, 0], [0, 0, float("nan")]], dict()),
    ],
)
def test_impossible_input_is_an_error_of_the_caller(numbers, positions, options):
    with pytest.raises(ValueError):
        native.single_point(numbers, positions, **options)


def test_the_hydrogen_bond_term_has_no_step():
    def bond(r):
        positions = [[0, 0, 0], [r, 0, 0], [-0.3, 0.9, 0], [2.7, 0, 0], [3.0, 0.5, 0.75], [3, 0.5, -0.75]]
        return energy((np.array([8, 1, 1, 8, 1, 1]), np.array(positions)), method="pm3-d3h4") - energy(
            (np.array([8, 1, 1, 8, 1, 1]), np.array(positions))
        )

    assert bond(1.1501) == pytest.approx(bond(1.1499), abs=1e-4)


@pytest.mark.parametrize("numbers, r, charge", [([17, 8, 1], 1.7, 0), ([17, 7, 1], 1.75, -1), ([17, 16, 1], 2.0, 0)])
def test_a_bond_of_a_halogen_is_no_halogen_bond(numbers, r, charge):
    positions = [[0, 0, 0], [r, 0, 0], [r + 0.3, 0.9, 0]]
    x = energy((numbers, positions), method="pm3-d3h4x", charge=charge)
    assert x == pytest.approx(
        energy((numbers, positions), method="pm3-d3h4", charge=charge), abs=1e-3
    )


@pytest.mark.parametrize(
    "numbers, r, expected",
    # MOPAC 23.2.5, PM6-D3H4X minus PM6-D3H4 for the bare pair, in kcal/mol.
    [((17, 8), 3.0, 0.379), ((35, 8), 3.0, 1.084), ((53, 7), 3.0, 0.792), ((53, 8), 3.0, 1.779)]
    + [((53, 16), 3.4, 2.4043), ((35, 7), 3.0, 6.086)],
)
def test_the_halogen_bond_parameters_are_those_of_d3h4x(numbers, r, expected):
    pair = (np.array(numbers), np.array([[0, 0, 0], [0, 0, r]]))
    odd = 1 + sum(numbers) % 2
    with_it, without = (
        native.single_point(*pair, method=m, multiplicity=odd)["heat_of_formation_kcal"]
        for m in ("pm3-d3h4x", "pm3-d3h4")
    )
    assert with_it - without == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize(
    "numbers, positions",
    [
        ([6, 8, 8], [[0, 0, 0], [0.7, 0.7, 0.6], [-0.7, -0.7, -0.6]]),
        ([1, 6, 7], [[-0.6, -0.6, -0.6], [0, 0, 0], [0.7, 0.7, 0.7]]),
        ([1, 6, 6, 1], [[-0.61, -0.62, -0.6], [0, 0, 0], [0.7, 0.7, 0.7], [1.3, 1.3, 1.3]]),
    ],
)
def test_a_linear_molecule_keeps_both_of_its_bending_modes(numbers, positions):
    relaxed = native.optimize(numbers, positions)["positions"]
    f = np.array(native.frequencies(numbers, relaxed)["frequencies_cm"])
    assert np.sum(np.abs(f) > 30) == 3 * len(numbers) - 5
    assert np.sum(np.abs(f) < 1) == 5


def test_a_chain_of_ions_stays_one():
    """From six pairs on, five electrons too many on one sodium atom have less energy."""
    def per_pair(n):
        return native.single_point([11, 17] * n, [[2.8 * i, 0, 0] for i in range(2 * n)])

    chains = [per_pair(n) for n in (4, 5, 6)]
    h = [c["heat_of_formation_kcal"] for c in chains]
    # MOPAC 23.2.5: -332.608 for six pairs.
    assert h[2] == pytest.approx(-332.608, abs=0.01)
    assert h[2] - h[1] == pytest.approx(h[1] - h[0], abs=0.5)
    assert max(np.abs(chains[2]["charges"])) < 1


def test_a_molecule_in_a_field_librates():
    """Upside down it stands on a saddle, and that has to show."""
    for field, signs in ((0.5, 1), (-0.5, -1)):
        x = native.optimize([8, 1, 1], WATER[1] * [0, 1, 1], field=[0, 0, field])["positions"]
        f = np.array(native.frequencies([8, 1, 1], x, field=[0, 0, field])["frequencies_cm"])
        assert np.sum(np.abs(f) < 1) == 3
        assert (f.min() < -100) == (signs < 0)


def test_a_long_bond_of_a_halogen_is_one_too():
    """Cl-N of nitrosyl chloride is 1.14 times the sum of the radii: 173 kcal/mol."""
    angle = np.radians(113.3)
    nocl = ([17, 7, 8], [[1.975, 0, 0], [0, 0, 0], [1.139 * np.cos(angle), 1.139 * np.sin(angle), 0]])
    assert energy(nocl, method="pm3-d3h4x") == pytest.approx(energy(nocl, method="pm3-d3h4"))


def test_a_halogen_bond_is_no_wall():
    def x(r):
        pair = ([17, 8], [[0, 0, 0], [0, 0, r]])
        d3h4, d3h4x = (energy(pair, method=m, charge=-1) for m in ("pm3-d3h4", "pm3-d3h4x"))
        return d3h4x - d3h4

    assert max(x(r) for r in np.linspace(1.7, 3, 27)) < 25.01 / 23.0605


@pytest.mark.parametrize("apart", [6, 8, 10, 15, 30])
def test_two_sodium_dimers_and_an_electron(apart):
    """Came out 125 kcal/mol above the sum of the fragments, where MOPAC is at most 20."""
    positions = [[0, 0, 0], [3.08, 0, 0], [0, apart, 0], [3.08, apart, 0]]
    r = native.single_point([11] * 4, positions, charge=-1, multiplicity=2)
    assert r["heat_of_formation_kcal"] < 0


def test_infrared_intensities_with_an_empty_spin_channel():
    """NaLi+ has one electron: the beta channel cannot respond, and the alpha one does."""
    numbers, positions = [11, 3], np.array([[0, 0, 0], [0, 0, 3.0]])
    got = np.array(native.ir_spectrum(numbers, positions, charge=1, multiplicity=2)["dipole_derivatives_e"])
    h = 1e-3
    ends = [
        np.array(native.single_point(numbers, positions + d, charge=1, multiplicity=2)["dipole_debye"])
        for d in (np.array([[0, 0, 0], [0, 0, h]]), np.array([[0, 0, 0], [0, 0, -h]]))
    ]
    slope = (ends[0] - ends[1])[2] / (2 * h) * 0.2081943
    # The dipole of an ion is about its centre of mass, which moves along.
    assert got.reshape(3, -1)[2, 5] == pytest.approx(slope, abs=0.35)


def test_whole_numbers_are_not_rounded():
    with pytest.raises(ValueError):
        native.single_point(*WATER, multiplicity=1.9)
    with pytest.raises(ValueError):
        native.periodic_single_point(*WATER, np.eye(3) * 9, kpts=[2.9, 1, 1])


# ---- the ASE calculator ----


def test_the_calculator_refuses_what_it_would_ignore():
    ase = pytest.importorskip("ase")
    from pm3_rs.ase import PM3

    with pytest.raises(TypeError):
        PM3(metod="pm3-d3")
    crystal = ase.Atoms("OH2", positions=WATER[1], cell=[9, 9, 9], pbc=True)
    crystal.calc = PM3(kpts=[2, 2, 2])
    for call in ("relax", "get_born_charges", "get_dielectric", "divide_and_conquer"):
        with pytest.raises(NotImplementedError, match="kpts"):
            getattr(crystal.calc, call)(crystal)
    crystal.calc = PM3(smearing_ev=0.2)
    with pytest.raises(NotImplementedError, match="smearing"):
        crystal.calc.get_phonons(crystal)
    molecule = ase.Atoms("OH2", positions=WATER[1], calculator=PM3(smearing_ev=0.2))
    with pytest.raises(NotImplementedError):
        molecule.get_potential_energy()


def test_set_changes_the_calculation():
    ase = pytest.importorskip("ase")
    from pm3_rs.ase import PM3

    water = ase.Atoms("OH2", positions=WATER[1], calculator=PM3())
    neutral = water.get_potential_energy()
    assert water.calc.set(charge=1, multiplicity=2) == {"charge": 1, "multiplicity": 2}
    assert water.get_potential_energy() > neutral + 5
    assert water.calc.todict() == {"charge": 1, "multiplicity": 2}
    with pytest.raises(TypeError):
        water.calc.set(charg=0)


def test_the_stress_of_a_slab_is_per_volume_in_ase():
    ase = pytest.importorskip("ase")
    from pm3_rs.ase import PM3

    slab = ase.Atoms("OH2", positions=WATER[1], cell=[5, 5.2, 20], pbc=[True, True, False])
    slab.calc = PM3()
    stress = slab.get_stress()
    ends = []
    for sign in (1, -1):
        moved = slab.copy()
        moved.set_cell(slab.cell[:] * [1 + sign * 1e-3, 1, 1], scale_atoms=True)
        moved.calc = PM3()
        ends.append(moved.get_potential_energy())
    assert stress[0] == pytest.approx((ends[0] - ends[1]) / 2e-3 / slab.get_volume(), abs=1e-6)


# ---- the command line ----


def command(tmp_path, *arguments):
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    return subprocess.run(
        [sys.executable, "-c", "from pm3_rs.cli import main; raise SystemExit(main())", *arguments],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=environment,
    )


def water_file(tmp_path, comment="water"):
    lines = [f"{s} {x} {y} {z}" for s, (x, y, z) in zip("OHH", WATER[1])]
    path = tmp_path / "water.xyz"
    path.write_text("\n".join(["3", comment, *lines]) + "\n")
    return path.name


def test_the_command_line_reads_the_cell_in_the_file(tmp_path):
    comment = 'Lattice="5.0 0.0 0.0 0.0 5.1 0.0 0.0 0.0 5.2" pbc="T T T"'
    out = command(tmp_path, "energy", water_file(tmp_path, comment))
    assert out.returncode == 0, out.stderr
    printed = float(out.stdout.split("Total energy per cell:")[1].split()[0])
    assert printed == pytest.approx(energy(WATER, np.diag([5.0, 5.1, 5.2])), abs=1e-6)


@pytest.mark.parametrize(
    "arguments",
    [
        ["energy", "--max-steps", "3"],
        ["energy", "--pressure", "5"],
        ["optimize", "--relax-cell"],
        ["energy", "--coefficients"],
        ["energy", "--charge", "nan"],
        ["energy", "--dc", "nan"],
        # One step is not enough, and a script has to notice.
        ["optimize", "--max-steps", "1", "--force-tol", "1e-6"],
    ],
)
def test_the_command_line_fails_where_it_did_not_do_what_was_asked(tmp_path, arguments):
    name = water_file(tmp_path)
    out = command(tmp_path, arguments[0], name, *arguments[1:])
    assert out.returncode != 0


def test_the_command_line_prints_partitioned_charges(tmp_path):
    out = command(tmp_path, "charges", water_file(tmp_path), "--dc", "5")
    assert out.returncode == 0 and "charges" in out.stdout


def test_one_structure_per_file(tmp_path):
    name = water_file(tmp_path)
    path = tmp_path / name
    path.write_text(path.read_text() + "H 5 5 5\n")
    assert command(tmp_path, "energy", name).returncode != 0


def test_a_periodic_relaxation_reports_the_force_it_ended_at(tmp_path):
    name = water_file(tmp_path)
    out = command(tmp_path, "optimize", name, "--cell", "9.5", "--max-steps", "1")
    printed = float(out.stdout.split("Largest force:")[1].split()[0])
    lines = (tmp_path / "water.pm3opt.xyz").read_text().split("\n")[2:5]
    positions = [[float(x) for x in line.split()[1:4]] for line in lines]
    f = raw.periodic_forces([8, 1, 1], positions, (np.eye(3) * 9.5).tolist())
    assert printed == pytest.approx(np.abs(f["forces_ev_per_angstrom"]).max(), rel=1e-3)


def test_a_chain_under_pressure_keeps_its_vacuum(tmp_path):
    (tmp_path / "hf.xyz").write_text("2\n\nF 0 5 5\nH 0.95 5 5\n")
    cell = ["--cell", "5,10,10", "--pbc", "x", "--relax-cell", "--pressure", "0.05"]
    out = command(tmp_path, "optimize", "hf.xyz", *cell)
    assert out.returncode == 0, out.stdout + out.stderr
    comment = (tmp_path / "hf.pm3opt.xyz").read_text().split("\n")[1]
    lattice = [float(x) for x in comment.split('"')[1].split()]
    assert lattice[4] == pytest.approx(10) and lattice[8] == pytest.approx(10)


# --- crystals: wavevectors, k-point states and polarization ------------------------------------


def _fcc(a):
    return np.array([[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]) * a


@pytest.mark.parametrize("far", [0, 2])
def test_bands_between_the_commensurate_wavevectors_match_the_direct_response(far):
    x = np.array([[0, 0, 0], [0.76, 0.58, 0], [-0.76, 0.58, 0.0]])
    cell = np.diag([5.0, 14.0, 14.0])
    chain = dict(pbc=[True, False, False])
    direct = native.phonons([8, 1, 1], x, cell, q=[0.05, 0, 0], kpts=[3, 1, 1], **chain)
    x[1, 0] += 5.0 * far
    bands = native.phonon_bands(
        [8, 1, 1], x, cell, supercell=[3, 1, 1], path=[[0, 0, 0], [0.05, 0, 0]], points=2, **chain
    )
    got = np.array(bands["frequencies_cm"])[-1]
    np.testing.assert_allclose(got[3:], direct["frequencies_cm"][3:], atol=4.0)


def test_silicon_fills_its_lowest_bands_at_every_wavevector():
    a = 5.43
    x = [[0, 0, 0], [a / 4] * 3]

    def at(q):
        return np.array(native.phonons([14, 14], x, _fcc(a), q=q)["frequencies_cm"])

    # Doubly degenerate at X by symmetry, and continuous up to it.
    edge = at([0.5, 0.5, 0.0])
    np.testing.assert_allclose(edge[::2], edge[1::2], atol=0.5)
    np.testing.assert_allclose(at([0.49, 0.49, 0.0]), edge, atol=25.0)


@pytest.mark.parametrize(
    "z, a, highest", [([14, 14], 5.43, -145.24), ([32, 32], 5.66, -176.612)]
)
def test_a_mesh_finds_the_bonded_state(z, a, highest):
    x = [[0, 0, 0], [a / 4] * 3]
    r = native.periodic_single_point(z, x, _fcc(a), kpts=[2, 2, 2])
    assert r["energy_ev"] < highest
    np.testing.assert_allclose(r["charges"], 0.0, atol=1e-5)


def test_a_mesh_finds_polyacetylene():
    y = 0.33
    x = [[0, y, 0], [1.23, -y, 0], [0, y + 1.09, 0], [1.23, -y - 1.09, 0]]
    r = native.periodic_single_point(
        [6, 6, 1, 1], x, np.diag([2.46, 14, 14]), pbc=[True, False, False], kpts=[2, 1, 1]
    )
    assert r["energy_ev"] < -266.59


def test_strings_of_a_berry_phase_are_on_one_branch():
    a = 4.08
    cell = _fcc(a)

    def total(h):
        x = [[0, 0, 0], [a / 2 + h, 0, 0]]
        r = native.berry_polarization([3, 1], x, cell, strings=8, kpts=[4, 4, 4])
        return np.array(r["total"]), np.array(r["quantum"])

    p0, quantum = total(0.0)
    p1, _ = total(0.01)
    turns = np.linalg.solve(quantum.T, p1 - p0)
    np.testing.assert_allclose(turns, np.round(turns), atol=0.02)
    # An ionic crystal with inversion about each ion has whole or half quanta.
    turns = 2 * np.linalg.solve(quantum.T, p0)
    np.testing.assert_allclose(turns, np.round(turns), atol=1e-3)


def test_a_finite_field_does_not_ask_in_which_cell_an_atom_is_written():
    a = 4.08
    cell = _fcc(a)

    def energy(shift):
        x = np.array([[0, 0, 0], [a / 2, 0, 0]]) + [[0, 0, 0], shift @ cell]
        r = native.finite_field([3, 1], x, cell, field=[0.02, 0, 0], kpts=[4, 4, 4])
        return np.array(r["polarization"]), r["energy_ev"]

    (p0, e0), (p1, e1) = energy(np.zeros(3)), energy(np.array([1, 0, 0]))
    assert abs(e0 - e1) < 1e-6
    # The polarization is known up to a quantum, a lattice vector over the volume.
    turns = np.linalg.solve(cell.T, p1 - p0) * abs(np.linalg.det(cell))
    turns /= 0.529177**2
    np.testing.assert_allclose(turns, np.round(turns), atol=1e-4)


def test_force_constants_of_a_charged_cell_have_its_charge():
    cell = np.diag([6.0, 12.0, 12.0])
    x = [[0, 0, 0], [0.76, 0.58, 0], [-0.76, 0.58, 0], [0, -0.6, 0.8]]
    o = dict(pbc=[True, False, False], charge=1.0)
    path = [[0, 0, 0], [0.5, 0, 0]]
    one = native.phonon_bands([8, 1, 1, 1], x, cell, supercell=[2, 1, 1], path=path, points=2, **o)
    direct = native.phonons([8, 1, 1, 1], x, cell, q=[0.5, 0, 0], kpts=[2, 1, 1], **o)
    np.testing.assert_allclose(
        np.array(one["frequencies_cm"])[-1][-6:], direct["frequencies_cm"][-6:], atol=5.0
    )


@pytest.mark.parametrize("partner", [6, 8])
def test_infrared_spectrum_of_a_radical_with_equal_orbitals(partner):
    length = 1.0
    d = np.array([0.3, 0.9, 0.5])
    d *= length / np.linalg.norm(d)
    a = native.ir_spectrum([partner, 1], [[0, 0, 0], d], multiplicity=2)
    b = native.ir_spectrum([partner, 1], [[0, 0, 0], [0, 0, length]], multiplicity=2)
    np.testing.assert_allclose(
        a["intensities_km_per_mol"][-1], b["intensities_km_per_mol"][-1], rtol=1e-3
    )
