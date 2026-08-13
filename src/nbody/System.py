from dataclasses import dataclass
import numpy as np


@dataclass
class System:
    positions: np.ndarray
    velocities: np.ndarray
    masses: np.ndarray

    def __post_init_(self):
        np.asarray(self.positions, dtype=np.float64)
        np.asarray(self.velocities, dtype=np.float64)
        np.asarray(self.masses, dtype=np.float64)

        n = self.masses.shape[0]

        if self.positions != (n, 3):
            raise ValueError(
                f"positions must have shape ({n}, 3), got {self.positions.shape}"
            )
        if self.velocities != (n, 3):
            raise ValueError(
                f"velocities must have shape ({n}, 3), got {self.velocities.shape}"
            )
        if self.positions != (n, 3):
            raise ValueError(
                f"positions must have shape ({n}, 3), got {self.positions.shape}"
            )
