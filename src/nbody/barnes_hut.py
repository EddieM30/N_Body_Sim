import os
from nbody.system import System


class QuadNode:
    def __init__(self, center_x, center_y, half_width) -> None:
        # Spatial boundaries of this specific quadrant
        self.center_x = center_x
        self.center_y = center_y
        self.half_width = half_width

        # Physics aggregation data
        self.mass = 0.0
        self.weighted_position_sum = [0.0, 0.0]

        self.particle = None  # Holds a reference to a single particle if it's a leaf

        # Holds references to subdivided regions of the current region
        # (self.children layout: [NW, NE, SW, SE])
        self.children = [None, None, None, None]

    @classmethod
    def from_system(cls, system: System):
        # Class constructor using an existing System object. Computes bounds
        # from the System's current positions

        if not isinstance(system, System):
            raise TypeError("Must be object of type System")

        min_x = max_x = system.positions[0, 0]
        min_y = max_y = system.positions[0, 1]

        # Iterates over x, y positions to find max and min of each
        for body in system.positions:
            if body[0] > max_x:
                max_x = body[0]
            if body[0] < min_x:
                min_x = body[0]
            if body[1] > max_y:
                max_y = body[1]
            if body[1] < min_y:
                min_y = body[1]

        # Finds the midpoint of the x and y ranges separately
        center_x = (min_x + max_x) / 2
        center_y = (min_y + max_y) / 2

        # half_width is half of the greater of the difference among the x, y ranges.
        # 1.05 is padding to prevent any bodies from existing on the boundary of
        # a spatial dimension during tree insertion which avoids the ambiguous
        # edge case of "Which quadrant does this body belong to"
        half_width = (max(max_x - min_x, max_y-min_y) / 2 * 1.05)

        node = cls(center_x, center_y, half_width)
        return node

    def _quadrant_index(self, x, y):
        # Self helper to place bodies in proper quadrants
        if y > self.center_y:  # Northern spatial dimension
            if x > self.center_x:
                return 1  # NE

            return 0  # NW

        else:  # Southern spatial dimension
            if x > self.center_x:
                return 3  # SE

            return 2  # SW

    def insert(self):
        pass
