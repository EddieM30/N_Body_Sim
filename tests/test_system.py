import numpy as np
import pytest
from nbody.system import System


def test_valid_construction_converts_to_float64_arrays():
    system = System(
        positions=[[0, 0, 0], [1, 0, 0]],
        velocities=[[0, 0, 0], [0, 1, 0]],
        masses=[1.0, 0.001],
    )

    assert system.positions.dtype == np.float64
    assert system.velocities.dtype == np.float64
    assert system.masses.dtype == np.float64


def test_stores_correct_values():
    system = System(
        positions=[[0, 0, 0], [1, 0, 0]],
        velocities=[[0, 0, 0], [0, 1, 0]],
        masses=[1.0, 0.001],
    )

    np.testing.assert_array_equal(system.positions, [[0, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(system.velocities, [[0, 0, 0], [0, 1, 0]])


def test_mismatched_positions_shape_raises():
    with pytest.raises(ValueError, match="positions must have shape"):
        system = System(
            positions=[[1, 0, 0]],
            velocities=[[0, 0, 0], [0, 1, 0]],
            masses=[1.0, 0.001],
        )


def test_mismatched_velocities_shape_raises():
    with pytest.raises(ValueError, match="velocities must have shape"):
        system = System(
            positions=[[0, 0, 0], [1, 0, 0]],
            velocities=[[0, 1, 0]],
            masses=[1.0, 0.001],
        )


def test_wrong_dimensionality_raises():
    with pytest.raises(ValueError, match="positions must have shape"):
        system = System(
            positions=[0, 0, 0],
            velocities=[[0, 0, 0], [1, 0, 0]],
            masses=[1.0, 0.001],
        )


def test_kinetic_energy_matches_expected_value():
    system = System(
        [[0, 0, 0], [5, 0, 0], [8, 0, 0]],
        [[0, 0, 0], [0, 2, 0], [0, 3, 0]],
        [8, 5, 2]
    )

    kinetic_energy = system.compute_kinetic_energy()

    np.testing.assert_allclose(kinetic_energy, 19.0)


def test_total_momentum_matches_expected_value():
    system = System(
        [[0, 0, 0], [5, 0, 0], [8, 0, 0]],
        [[0, 0, 0], [0, 2, 0], [0, 3, 0]],
        [8, 5, 2]
    )

    total_momentum = system.compute_total_momentum()

    np.testing.assert_allclose(total_momentum, [0, 16, 0])
