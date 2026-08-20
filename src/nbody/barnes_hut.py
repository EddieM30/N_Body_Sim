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

    def _subdivide(self):
        # Creates subregions from parent's region and places them in self.children

        # All of the children's half_width is half of the parents half_width
        new_half_width = self.half_width / 2

        # For the four sub-regions, we compute the center x, y coordinates using
        # the new_half_width.
        # Subtract from x for west
        # Add to x for east
        # Subtract from y for south
        # Add to y for north.
        NW = QuadNode(self.center_x - new_half_width,
                      self.center_y + new_half_width, new_half_width)
        NE = QuadNode(self.center_x + new_half_width,
                      self.center_y + new_half_width, new_half_width)
        SW = QuadNode(self.center_x - new_half_width,
                      self.center_y - new_half_width, new_half_width)
        SE = QuadNode(self.center_x + new_half_width,
                      self.center_y - new_half_width, new_half_width)

        self.children = [NW, NE, SW, SE]

    def insert(self, x, y, mass):
        # Case 1: empty leaf -- stores the body directly as self.particle
        if self.particle is None and all(c is None for c in self.children):
            self.particle = (x, y, mass)

        # Case 2: leaf already holds one body -- subdivide, then re-insert both
        # existing body and new body into whichever of the four subregions
        # they belong to (recursive -- can cascade if bodies land in the same
        # subregion as another body)
        elif self.particle is not None:
            old_x, old_y, old_mass = self.particle[0], self.particle[1], self.particle[2]
            self._subdivide()
            self.particle = None

            child = self.children[self._quadrant_index(old_x, old_y)]
            child.insert(old_x, old_y, old_mass)

            child = self.children[self._quadrant_index(x, y)]
            child.insert(x, y, mass)

        # Case 3: Already subdivided -- route the new body into the correct
        # existing child via _quadrant_index (recursive -- can cascade if bodies
        # land in the same subregion as another body)
        else:
            child = self.children[self._quadrant_index(x, y)]
            child.insert(x, y, mass)

        # mass/weighted_position_sum update unconditionally, outside
        # the if/elif/else -- every node an insertion passes through needs its
        # aggregate sums updated regardless of which case applies at that node
        self.mass += mass
        self.weighted_position_sum[0] += (mass * x)
        self.weighted_position_sum[1] += (mass * y)

    def __str__(self):
        return f"""Center_x: {self.center_x}
Center_y: {self.center_y}
Half_width: {self.half_width}
Mass: {self.mass}
Weighted Position Sum: {self.weighted_position_sum}
Particle: {self.particle}
Children: {self.children}"""

    def print_tree(self, depth=0):
        prefix = "--" * depth
        if self.particle is not None:
            print(f"{prefix}Center_x: {self.center_x}, Center_y: {self.center_y}, Half_width: {self.half_width}, Mass: {self.mass}, Particle: {self.particle}")
        else:
            print(prefix, "(empty)")

        for child in self.children:
            if child is not None:
                child.print_tree(depth + 1)
