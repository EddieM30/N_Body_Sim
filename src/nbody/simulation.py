import numpy as np
from nbody.integrators import leap_frog_step


class Simulation:
    def __init__(self, system, G, eps, dt) -> None:
        self.system = system
        self.G = G
        self.eps = eps
        self.dt = dt

    def step(self):
        leap_frog_step(self.system, self.G, self.eps, self.dt)

    def run(self, steps):
        N = self.system.positions.shape[0]
        trace_array = np.ndarray((steps + 1, N, 3))
        trace_array[0] = self.system.positions
        for i in range(steps):
            self.step()
            trace_array[i + 1] = self.system.positions

        return trace_array
