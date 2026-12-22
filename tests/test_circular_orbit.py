import numpy as np
import pytest

from nbody.constants import G
from nbody.simulation import Simulation
from nbody.system import System


def helper_method(steps):

    sun_earth = System(
        [[0, 0, 0], [1, 0, 0]],
        [[0, 0, 0], [0, np.sqrt(G), 0]],
        [1, 1e-30]
    )

    trace_array = Simulation(sun_earth, G, 1e-20,
                             ((2 * np.pi)/np.sqrt(G))/steps).run(steps)
    error = trace_array[-1, 1] - trace_array[0, 1]
    norm = np.linalg.norm(error)
    return norm


def test_circular_orbit():
    for steps in (1000, 2000, 4000):
        print(steps, helper_method(steps))


def test_leapfrog_is_second_order():
    step_1000 = helper_method(1000)
    step_2000 = helper_method(2000)

    value = step_1000 / step_2000

    assert value == pytest.approx(4, rel=0.01)


def test_circular_orbit_closes():
    step_1000 = helper_method(1000)
    assert step_1000 < 1e-4
