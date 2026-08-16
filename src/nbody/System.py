import numpy as np


class System:
    def __init__(self, positions, velocities, masses):
        self.positions = np.asarray(positions, dtype=np.float64)
        self.velocities = np.asarray(velocities, dtype=np.float64)
        self.masses = np.asarray(masses, dtype=np.float64)

        # Shape is checked after converting to arrays above, since plain
        # Python lists don't have a .shape attribute to check in the first
        # place. Comparing the full (n, 3) tuple in one shot (rather than
        # checking ndim and each dimension separately) catches a wrong body
        # count, wrong dimensionality, and wrong component count all at once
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

    def compute_total_momentum(self):
        velocities = self.velocities

        # Reshape masses from (N,) to (N,1) so it broadcasts against
        # velocities' (N,3) shape, scaling each body's velocity by its own mass
        masses = self.masses[:, np.newaxis]

        directional_momentum = velocities * masses

        # Sums every body's momentum vector into one (3,) total: the system's
        # combined momentum in x, y, and z, not any single body's
        total_system_momentum = directional_momentum.sum(0)
        return total_system_momentum
