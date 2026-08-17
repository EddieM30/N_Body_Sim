import numpy as np
from nbody.simulation import Simulation
from nbody.system import System
from nbody.constants import G, eps
from nbody.integrators import leap_frog_step


def test_simulation_instantiates():
    system = System(
        [[0, 0, 0], [3, 5, 6], [7, 7, 7], [5, 9, 8]],
        [[0, 0, 0], [2, 3, 4], [5, 4, 3], [5, 8, 1]],
        [9, 2, 5, 6]
    )

    simulation = Simulation(system, G, eps, 1)

    assert simulation.system is system
    assert simulation.G == G
    assert simulation.eps == 0.1
    assert simulation.dt == 1


def test_run_matches_manual_stepping():
    system_1 = System(
        [[0, 0, 0], [3, 5, 6], [7, 7, 7], [5, 9, 8]],
        [[0, 0, 0], [2, 3, 4], [5, 4, 3], [5, 8, 1]],
        [9, 2, 5, 6]
    )
    system_2 = System(
        [[0, 0, 0], [3, 5, 6], [7, 7, 7], [5, 9, 8]],
        [[0, 0, 0], [2, 3, 4], [5, 4, 3], [5, 8, 1]],
        [9, 2, 5, 6]
    )

    simulation = Simulation(system_1, G, eps, 1)
    trace_array = simulation.run(100)

    for i in range(100):
        leap_frog_step(system_2, G, eps, 1)

    np.testing.assert_equal(simulation.system.positions, system_2.positions)
    np.testing.assert_equal(simulation.system.velocities, system_2.velocities)

    np.testing.assert_equal(trace_array.shape, (100 + 1, 4, 3))


def test_run_records_initial_position_at_index_zero():
    system = System(
        [[0, 0, 0], [3, 4, 5], [7, 6, 5]],
        [[0, 0, 0], [1, 2, 1], [4, 3, 2]],
        [9, 6, 7]
    )
    initial_pos = system.positions[0].copy()
    sim = Simulation(system, G, eps, 1)
    record = sim.run(100)

    np.testing.assert_equal(initial_pos, record[0, 0])
