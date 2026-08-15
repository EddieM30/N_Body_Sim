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

    def compute_kinetic_energy(self):
        speed_squared = self.velocities**2

        # Collapses the three velocity components into a single number per body:
        # vx^2 + vy^2 + vz^2. Pythagorean Theorem in 3D
        speed_squared = (speed_squared.sum(-1))
        kin_energy_arr = (speed_squared * self.masses) * 0.5

        # Returns the sum of every body's individual kinetic energy into one
        # number representing the total kinetic energy for the system
        return kin_energy_arr.sum(0)
