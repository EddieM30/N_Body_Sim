from dataclasses import dataclass
import numpy as np


class System:
    def __init__(self, positions: np.ndarray, velocities: np.ndarray, masses: np.ndarray):
        self.positions = np.asarray(positions, dtype=np.float64)
        self.velocities = np.asarray(velocities, dtype=np.float64)
        self.masses = np.asarray(masses, dtype=np.float64)

        n = self.masses.shape[0]
        if self.positions.shape != (n, 3):
            raise ValueError(
                f"positions must have shape ({n}, 3), got ({self.positions.shape})"
            )
        if self.velocities.shape != (n, 3):
            raise ValueError(
                f"velocities must have shape ({n}, 3), got ({self.velocities.shape})"
            )
