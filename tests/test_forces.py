import numpy as np
from nbody.system import System
from nbody.forces import compute_accelerations, compute_potential_energy
from nbody.constants import G, eps


def test_matches_verified_output():
    system = System(
        [[0, 0, 0], [2, 3, 4], [5, 6, 7]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [6, 3, 2]
    )

    accelerations = compute_accelerations(system, G, eps)

    np.testing.assert_allclose(accelerations,
                               [[1.38711679e-05,  2.00383556e-05,  2.62055433e-05],
                                [-1.00350112e-05, -2.13448582e-05, -3.26547053e-05],
                                [-2.65609870e-05, -2.80977795e-05, -2.96345721e-05]])


def test_single_body_has_zero_acceleration():
    system = System(
        [[0, 0, 0]],
        [[0, 0, 0]],
        [6]
    )

    acc = compute_accelerations(system, G, eps)

    np.testing.assert_allclose(acc, [[0, 0, 0]])


def test_two_body_forces_are_equal_and_opposite():
    system = System(
        [[0, 0, 0], [3, 2, 6]],
        [[0, 0, 0], [1, 0, 5]],
        [6, 3]
    )

    acc = compute_accelerations(system, G, eps)

    np.testing.assert_allclose(
        system.masses[0] * acc[0], (system.masses[1] * acc[1]) * -1)


def test_two_body_acceleration_points_towards_other_body():
    system = System(
        [[0, 0, 0], [5, 0, 0]],
        [[0, 0, 0], [0, 0, 0]],
        [6, 6]
    )

    acc = compute_accelerations(system, G, eps)

    assert acc[0, 0] > 0
    assert acc[1, 0] < 0

    assert acc[0, 1] == 0
    assert acc[0, 2] == 0
    assert acc[1, 1] == 0
    assert acc[1, 2] == 0


def test_softening_prevents_division_by_zero():
    system = System(
        [[0, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 0, 0]],
        [4, 6]
    )

    acc = compute_accelerations(system, G, eps)

    assert np.all(np.isfinite(acc))


# TODO: add a regression test for compute_potential_energy using the
# scratch/testing.py example (positions/masses/G/eps already hand-verified
# to -0.003934716901918666)
def test_compute_potential_energy():
    system = System(
        [[0, 0, 0], [5, 0, 0], [8, 0, 0]],
        [[0, 0, 0], [0, 2, 0], [0, 3, 0]],
        [8, 5, 2]
    )

    potential_energy = compute_potential_energy(system, G, eps)

    np.testing.assert_allclose(potential_energy, -0.003934716901918666)


def test_output_shape_matches_number_of_bodies():
    system = System(
        [[0, 0, 0], [3, 2, 5], [5, 4, 2]],
        [[4, 5, 7], [7, 6, 5], [2, 7, 4]],
        [5, 3, 7]
    )

    acc = compute_accelerations(system, G, eps)

    assert acc.shape == system.positions.shape
