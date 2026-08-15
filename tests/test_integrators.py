import numpy as np
from nbody.system import System
from nbody.forces import compute_accelerations, G, eps
from nbody.integrators import leap_frog_step


def test_matches__hand_verified_output():
    system = System(
        [[0, 0, 0], [5, 0, 0], [8, 0, 0]],
        [[0, 0, 0], [0, 2, 0], [0, 3, 0]],
        [8, 5, 2]
    )

    leap_frog_step(system, G, eps, 1)

    np.testing.assert_allclose(system.positions, [[3.40259660e-05, 0.00000000e+00, 0.00000000e+00],
                                                  [4.99998528e+00, 2.00000000e+00,
                                                      0.00000000e+00],
                                                  [7.99990071e+00, 3.00000000e+00, 0.00000000e+00]])

    np.testing.assert_allclose(system.velocities, [[6.13761669e-05,  1.08455045e-05,  0.00000000e+00],
                                                   [-2.47671188e-05,  1.99999414e+00,
                                                       0.00000000e+00],
                                                   [-1.83586871e-04,  2.99997127e+00,  0.00000000e+00]])


def test_conserves_energy_over_many_steps():
    system = System(
        [[0, 0, 0], [5, 0, 0], [8, 0, 0]],
        [[0, 0, 0], [0, 2, 0], [0, 3, 0]],
        [8, 5, 2]
    )

    # TODO: record total energy (system.compute_kinetic_energy() +
    # compute_potential_energy(system, G, eps)) before stepping, run
    # leap_frog_step in a loop for many steps, then assert the total energy
    # afterward stays within a small tolerance of the starting value
