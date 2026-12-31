import random
import time
from nbody.system import System


def build_rand_system(N, seed, planar=False):

    random.seed(seed)
    bodies = []
    velocities = []
    masses = []
    if planar:
        for _ in range(N):
            b = [random.uniform(1, 100), random.uniform(
                1, 100), 0]
            v = [0, 0, 0]
            m = random.uniform(1, 100)
            bodies.append(b)
            velocities.append(v)
            masses.append(m)
    else:
        for _ in range(N):
            b = [random.uniform(1, 100), random.uniform(
                1, 100), random.uniform(1, 100)]
            v = [0, 0, 0]
            m = random.uniform(1, 100)
            bodies.append(b)
            velocities.append(v)
            masses.append(m)

    return System(bodies, velocities, masses)


def reset_sim_to_original_pos_vel(sim, positions, velocities, accelerations):
    pos = positions.copy()
    vel = velocities.copy()
    if accelerations is not None:
        acc = accelerations.copy()
        sim.accelerations = acc
    else:
        sim.accelerations = None

    sim.system.positions = pos
    sim.system.velocities = vel


def timer(function, setup=None):
    time_list = []
    if setup is not None:
        setup()
    function()
    for _ in range(5):
        if setup is not None:
            setup()
        start = time.perf_counter()
        function()
        end = time.perf_counter()

        timing = end - start
        time_list.append(timing)
    return time_list
