import random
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
