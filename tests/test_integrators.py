import numpy as np
from unittest.mock import Mock
from nbody.system import System
from nbody.forces import compute_accelerations, compute_potential_energy
from nbody.constants import G, eps
from nbody.integrators import leap_frog_step
from nbody.helper_functions import build_rand_system, reset_sim_to_original_pos_vel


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

    init_total_energy = system.compute_kinetic_energy(
    ) + compute_potential_energy(system, G, eps)

    count = 0
    while (count != 100):
        leap_frog_step(system, G, eps, 1)
        count += 1

    end_total_energy = system.compute_kinetic_energy(
    ) + compute_potential_energy(system, G, eps)

    np.testing.assert_allclose(init_total_energy, end_total_energy, rtol=1e-4)


def test_momentum_conservation_over_many_steps():
    system = System(
        [[1.5, -2.0, 3.0], [-4.0, 1.0, 0.5],
         [2.0, 3.5, -1.5], [-1.0, -3.0, 2.5], [0.5, 2.0, -4.0]],
        [[0.5, -0.2, 0.1], [-0.3, 0.4, -0.1],
         [0.2, 0.1, 0.3], [-0.1, -0.3, 0.2], [0.4, -0.1, -0.2]],
        [3.7, 1.2, 5.4, 2.8, 0.9]
    )

    init_momentum = system.compute_total_momentum()

    count = 0
    while (count <= 100):
        leap_frog_step(system, G, eps, 1)
        count += 1

    end_momentum = system.compute_total_momentum()

    np.testing.assert_allclose(init_momentum, end_momentum, atol=1e-8)


def test_single_body_moves_in_straight_line():
    system = System(
        [[0, 0, 0]],
        [[2, 3, 6]],
        [6]
    )

    init_pos = [0, 0, 0]
    final_pos = init_pos + system.velocities * 1 * 100

    count = 0
    while (count < 100):
        leap_frog_step(system, G, eps, 1)
        count += 1

    np.testing.assert_allclose(system.positions, final_pos)
    np.testing.assert_equal(system.velocities, [[2, 3, 6]])


def test_zero_timestep_leaves_system_unchanged():
    system = System(
        [[1.5, -2.0, 3.0], [-4.0, 1.0, 0.5],
         [2.0, 3.5, -1.5], [-1.0, -3.0, 2.5], [0.5, 2.0, -4.0]],
        [[0.5, -0.2, 0.1], [-0.3, 0.4, -0.1],
         [0.2, 0.1, 0.3], [-0.1, -0.3, 0.2], [0.4, -0.1, -0.2]],
        [3.7, 1.2, 5.4, 2.8, 0.9]
    )

    pos_copy = system.positions.copy()
    vel_copy = system.velocities.copy()

    count = 0
    while (count < 100):
        leap_frog_step(system, G, eps, 0)
        count += 1

    np.testing.assert_equal(pos_copy, system.positions)
    np.testing.assert_equal(vel_copy, system.velocities)


def test_leapfrog_reuse_accelerations():
    system1 = build_rand_system(50, 33)  # No reuse
    system2 = build_rand_system(50, 33)  # Reuse
    acc = None

    sys1_pos_vel = []
    sys2_pos_vel = []

    for _ in range(50):
        leap_frog_step(system1, 1, 1e-20, 1)
        sys1_pos_vel.append([[system1.positions], [system1.velocities]])

    for _ in range(50):
        acc = leap_frog_step(
            system2, 1, 1e-20, 1, force_function=(compute_accelerations), accelerations=acc)
        sys2_pos_vel.append([[system2.positions], [system2.velocities]])

    np.testing.assert_equal(sys1_pos_vel[0][-1], sys2_pos_vel[0][-1])
    np.testing.assert_equal(sys1_pos_vel, sys2_pos_vel)


def test_leapfrog_with_reuse_makes_one_force_call_per_step():
    system = build_rand_system(20, 33)
    force = Mock(wraps=compute_accelerations)
    steps = 10
    acc = None

    for _ in range(steps):
        acc = leap_frog_step(system, 1, 1e-20, 0.1,
                             force_function=force, accelerations=acc)

    # One call for the first step's starting accelerations, then one per step.
    assert force.call_count == steps + 1


def test_leapfrog_without_reuse_makes_two_force_calls_per_step():
    system = build_rand_system(20, 33)
    force = Mock(wraps=compute_accelerations)
    steps = 10

    for _ in range(steps):
        leap_frog_step(system, 1, 1e-20, 0.1, force_function=force)

    assert force.call_count == 2 * steps
