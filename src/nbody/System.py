import numpy as np


class System:
    def __init__(self, positions, velocities, masses):
        self.positions = np.asarray(positions, dtype=np.float64)
        self.velocities = np.asarray(velocities, dtype=np.float64)
        self.masses = np.asarray(masses, dtype=np.float64)

        n = self.masses.shape[0]
        if self.positions.shape != (n, 3):
            raise ValueError(
                f"positions must have shape ({n}, 3), got {self.positions.shape}"
            )
        if self.velocities.shape != (n, 3):
            raise ValueError(
                f"velocities must have shape ({n}, 3), got {self.velocities.shape}"
            )

    # TODO: add comments explaining the squared-speed-per-body step and why
    # the final sum collapses to a single scalar (total system energy)
    def compute_kinetic_energy(self):
        speed_squared = self.velocities**2
        speed_squared = (speed_squared.sum(-1))
        kin_energy_arr = (speed_squared * self.masses) * 0.5
        return kin_energy_arr.sum(0)
