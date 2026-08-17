import numpy as np
from nbody.io import load_system


def test_load_system_from_two_body_json():
    system = load_system("examples/two_body.json")

    np.testing.assert_equal(system.positions, [[0, 0, 0], [1, 0, 0]])
    np.testing.assert_equal(system.velocities, [[0, 0, 0], [0, 1, 0]])
    np.testing.assert_equal(system.masses, [1.0, 0.001])
