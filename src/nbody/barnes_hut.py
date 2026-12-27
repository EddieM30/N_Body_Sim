import numpy as np
from nbody.system import System


class QuadNode:
    # Deepest a node can sit below the root. A cell at this depth is the
    # root's width divided by 2**20, so bodies closer together than that end
    # up in the same leaf instead of subdividing forever (see insert)
    MAX_DEPTH = 20

    def __init__(self, center_x, center_y, half_width) -> None:
        # Spatial boundaries of this specific quadrant
        self.center_x = center_x
        self.center_y = center_y
        self.half_width = half_width

        # Physics aggregation data
        self.mass = 0.0
        self.weighted_position_sum = [0.0, 0.0]

        # The bodies stored in this node if it's a leaf, as a list of
        # (x, y, mass) tuples. Always a list: empty for an empty or subdivided
        # node, one entry for a normal leaf, and more than one only at
        # MAX_DEPTH, where bodies that can't be separated share a leaf
        self.particle = []

        # Holds references to subdivided regions of the current region
        # (self.children layout: [NW, NE, SW, SE])
        self.children: list[QuadNode | None] = [None, None, None, None]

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

    def insert(self, x, y, mass, depth=0):
        # Case 1: empty leaf -- stores the body as a one-item list
        if not self.particle and all(c is None for c in self.children):
            self.particle = [(x, y, mass)]

        # Case 2: leaf already holds a body
        elif self.particle:
            # Case 2a: at MAX_DEPTH -- subdividing further would never separate
            # these bodies (identical or nearly identical positions), so the
            # new body joins this leaf's list instead
            if depth >= self.MAX_DEPTH:
                self.particle.append((x, y, mass))

            # Case 2b: below MAX_DEPTH -- subdivide, then re-insert both
            # existing body and new body into whichever of the four subregions
            # they belong to (recursive -- can cascade if bodies land in the
            # same subregion as another body). A leaf above MAX_DEPTH holds
            # exactly one body, so particle[0] is the existing one
            else:
                old_x, old_y, old_mass = self.particle[0][0], self.particle[0][1], self.particle[0][2]
                self._subdivide()
                self.particle = []

                child = self.children[self._quadrant_index(old_x, old_y)]
                child.insert(old_x, old_y, old_mass, depth + 1)

                child = self.children[self._quadrant_index(x, y)]
                child.insert(x, y, mass, depth + 1)

        # Case 3: Already subdivided -- route the new body into the correct
        # existing child via _quadrant_index (recursive -- can cascade if bodies
        # land in the same subregion as another body)
        else:
            child = self.children[self._quadrant_index(x, y)]
            child.insert(x, y, mass, depth + 1)

        # mass/weighted_position_sum update unconditionally, outside
        # the if/elif/else -- every node an insertion passes through needs its
        # aggregate sums updated regardless of which case applies at that node
        self.mass += mass
        self.weighted_position_sum[0] += (mass * x)
        self.weighted_position_sum[1] += (mass * y)

    def force_traversal(self, x, y, mass, G, eps, theta) -> tuple:
        # Returns the (ax, ay) acceleration on a body at (x, y). mass isn't
        # used (acceleration doesn't depend on the body's own mass)

        # Empty region: nothing here to pull on the body
        if self.mass == 0:
            return (0, 0)

        # Leaf: exact force from every body stored here (more than one only
        # at MAX_DEPTH)
        if self.particle:
            ax, ay = 0, 0
            for particle in self.particle:

                px = particle[0]
                py = particle[1]
                pmass = particle[2]

                # Skip the query body itself. Any other body at this exact
                # position is skipped too, which is fine -- its pull would be
                # zero anyway since dx and dy are both 0
                if (px, py) == (x, y):
                    continue
                dx, dy = px - x, py - y

                displacement_vector = (dx**2, dy**2)
                denominator = (
                    displacement_vector[0] + displacement_vector[1] + eps)**1.5

                ax += (dx / denominator) * (G * pmass)
                ay += (dy / denominator) * (G * pmass)

            return (ax, ay)

        # Internal node: either treat the whole region as one body at its
        # center of mass (far enough away, per theta) or recurse into the
        # children (too close to approximate)
        # com_x & y is the center of mass x, y coordinates
        com_x = self.weighted_position_sum[0] / self.mass
        com_y = self.weighted_position_sum[1] / self.mass

        # distance formula using **0.5 rather than the square root function
        distance_from_com = ((x - com_x)**2 + (y - com_y)**2)**0.5
        full_width = 2 * self.half_width

        # a truthy value to check if the query body resides inside the node
        inside_node = (self.center_x + self.half_width) >= x >= (self.center_x - self.half_width) and (
            self.center_y + self.half_width) >= y >= (self.center_y - self.half_width)

        if not inside_node and full_width < theta * distance_from_com:
            dx, dy = com_x - x, com_y - y
            displacement_vector = (dx**2, dy**2)
            denominator = (
                displacement_vector[0] + displacement_vector[1] + eps)**1.5

            ax = (dx/denominator) * (G * self.mass)
            ay = (dy/denominator) * (G * self.mass)

            return (ax, ay)

        ax, ay = 0, 0
        for child in self.children:
            if child is not None:
                compute_acc = child.force_traversal(
                    x, y, mass, G, eps, theta)
                ax += compute_acc[0]
                ay += compute_acc[1]
        return (ax, ay)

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

        print(f"{prefix}Center_x: {self.center_x}, Center_y: {self.center_y}, Half_width: {self.half_width}, Mass: {self.mass}")
        for body in self.particle:
            print(f"{prefix + '-'} {body}")

        for child in self.children:
            if child is not None:
                child.print_tree(depth + 1)


# Barnes-Hut counterpart to forces.compute_accelerations -- same (N, 3)
# signature/return shape so it can be swapped in as a drop-in replacement.
# Standalone (not a QuadNode method) since it doesn't act on any one node --
# it builds its own fresh tree every call, since positions change every step.
def compute_accelerations_barnes_hut(system, G, eps, theta):
    root = QuadNode.from_system(system)

    N = len(system.positions)
    arr = np.zeros((N, 3))

    # Phase 1: fully build the tree before querying it -- force_traversal's
    # mass/center-of-mass approximations for any body depend on every other
    # body already being inserted, so this loop has to finish first.
    for i in range(len(system.positions)):
        x = system.positions[i, 0]
        y = system.positions[i, 1]
        mass = system.masses[i]
        root.insert(x, y, mass)

    # Phase 2: query the completed tree once per body, writing results into
    # the pre-allocated array. z-column stays 0 -- the tree is 2D only.
    for i in range(len(system.positions)):
        x = system.positions[i, 0]
        y = system.positions[i, 1]
        mass = system.masses[i]
        accel_tuple = root.force_traversal(x, y, mass, G, eps, theta)

        arr[i, 0] = accel_tuple[0]
        arr[i, 1] = accel_tuple[1]

    return arr
