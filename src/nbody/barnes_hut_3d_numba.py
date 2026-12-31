import numpy as np
from numba import njit, prange

MAX_DEPTH = 20


@njit(cache=True)
def create_node(center_x, center_y, center_z, half_width, masses, centers, half_widths, weighted_pos_sums, particles, children, counter):
    if counter[0] == len(masses):
        return -1

    node = counter[0]

    centers[node, 0] = center_x
    centers[node, 1] = center_y
    centers[node, 2] = center_z

    weighted_pos_sums[node, 0] = 0.0
    weighted_pos_sums[node, 1] = 0.0
    weighted_pos_sums[node, 2] = 0.0

    children[node, :] = -1
    masses[node] = 0.0
    half_widths[node] = half_width

    particles[node] = -1

    counter[0] += 1

    return node


def build_tree(positions, masses, nodes_per_body=8):
    N = len(masses)

    if positions.shape != (N, 3):
        raise TypeError("Positions must match shape (N, 3)")

    capacity = nodes_per_body*N
    min_x = max_x = positions[0, 0]
    min_y = max_y = positions[0, 1]
    min_z = max_z = positions[0, 2]

    for body in positions:
        if body[0] > max_x:
            max_x = body[0]
        if body[0] < min_x:
            min_x = body[0]
        if body[1] > max_y:
            max_y = body[1]
        if body[1] < min_y:
            min_y = body[1]
        if body[2] > max_z:
            max_z = body[2]
        if body[2] < min_z:
            min_z = body[2]

    center_x = (min_x + max_x) / 2
    center_y = (min_y + max_y) / 2
    center_z = (min_z + max_z) / 2

    half_width = (max(max_x - min_x, max_y -
                      min_y, max_z - min_z) / 2 * 1.05)
    while True:
        node_masses = np.ones(capacity)
        node_half_widths = np.zeros(capacity)
        node_particles = np.full(capacity, -1, dtype=np.int64)
        node_centers = np.zeros((capacity, 3))
        node_weighted_pos_sums = np.ones((capacity, 3))
        node_children = np.full((capacity, 8), -1, dtype=np.int64)
        node_counter = np.zeros(1, dtype=np.int64)
        next_body = np.full((N), -1, dtype=np.int64)

        node = create_node(center_x, center_y, center_z, half_width, node_masses,
                           node_centers, node_half_widths, node_weighted_pos_sums, node_particles, node_children, node_counter)

        tree = (node_masses, node_centers, node_half_widths,
                node_weighted_pos_sums, node_particles, node_children, next_body)

        result = loop_over_bodies(
            tree_tup=(tree, node_counter), positions=positions, masses=masses)

        if result == -1:
            nodes_per_body = nodes_per_body * 2
            capacity = nodes_per_body * N
        if nodes_per_body > 256:
            raise RuntimeError(
                "The tree needed more than the maximum number of nodes per body: bodies either extremely clustered or sitting on each other")

        if result != -1:
            return (tree, node_counter)


@njit(cache=True)
def loop_over_bodies(tree_tup, positions, masses):
    tree, node_counter = tree_tup
    result = 0
    for i in range(len(masses)):
        result = insert((tree, node_counter), positions, masses, i)
        if result == -1:
            return result
    return result


@njit(cache=True)
def octant_index(x, y, z, center_x, center_y, center_z):
    index_return = 0

    index_return += 1 if x > center_x else 0
    index_return += 2 if y > center_y else 0
    index_return += 4 if z > center_z else 0

    return index_return


@njit(cache=True)
def insert(tree_tup, positions, masses, body_id):
    node_id = 0
    depth_counter = 0
    tree, counter = tree_tup
    node_masses = tree[0]
    node_centers = tree[1]
    node_half_widths = tree[2]
    node_weighted_pos_sums = tree[3]
    node_particles = tree[4]
    node_children = tree[5]
    next_body = tree[6]

    while True:
        if node_particles[node_id] == -1 and node_children[node_id, 0] == -1:
            node_particles[node_id] = body_id
            update_mass_and_weight_pos_sum(
                node_masses, positions, masses, node_weighted_pos_sums, node_id, body_id)
            return 0

        if depth_counter >= MAX_DEPTH:
            next_body[body_id] = node_particles[node_id]
            node_particles[node_id] = body_id
            update_mass_and_weight_pos_sum(
                node_masses, positions, masses, node_weighted_pos_sums, node_id, body_id)
            return 0

        if node_particles[node_id] != -1:
            if counter[0] + 8 > len(node_masses):
                return -1

            old_body_ref = node_particles[node_id]
            node_particles[node_id] = -1

            new_half_width = node_half_widths[node_id] / 2

            for i in range(8):
                dx = new_half_width if (i & 1) else -new_half_width
                dy = new_half_width if (i & 2) else -new_half_width
                dz = new_half_width if (i & 4) else -new_half_width

                center_x = node_centers[node_id, 0] + dx
                center_y = node_centers[node_id, 1] + dy
                center_z = node_centers[node_id, 2] + dz

                new_node = create_node(center_x, center_y, center_z, new_half_width, node_masses,
                                       node_centers, node_half_widths, node_weighted_pos_sums, node_particles, node_children, counter)
                node_children[node_id][i] = new_node

            octant = octant_index(positions[old_body_ref][0], positions[old_body_ref]
                                  [1], positions[old_body_ref][2], node_centers[node_id, 0], node_centers[node_id, 1], node_centers[node_id, 2])

            child = node_children[node_id, octant]
            update_mass_and_weight_pos_sum(
                node_masses, positions, masses, node_weighted_pos_sums, child, old_body_ref)
            node_particles[child] = old_body_ref

        else:
            octant = octant_index(positions[body_id][0], positions[body_id]
                                  [1], positions[body_id][2], node_centers[node_id, 0], node_centers[node_id, 1], node_centers[node_id, 2])
            child = node_children[node_id, octant]
            update_mass_and_weight_pos_sum(
                node_masses, positions, masses, node_weighted_pos_sums, node_id, body_id)
            node_id = child
            depth_counter += 1


@njit(cache=True)
def update_mass_and_weight_pos_sum(node_masses, positions, masses, node_weighted_pos_sums, node_id, body_id):
    node_masses[node_id] += masses[body_id]
    node_weighted_pos_sums[node_id][0] += (masses[body_id]
                                           * positions[body_id][0])
    node_weighted_pos_sums[node_id][1] += (masses[body_id]
                                           * positions[body_id][1])
    node_weighted_pos_sums[node_id][2] += (masses[body_id]
                                           * positions[body_id][2])


@njit(cache=True)
def force_query(tree_tup, positions, masses, body_id, G, eps, theta):
    tree, counter = tree_tup
    node_masses = tree[0]
    node_centers = tree[1]
    node_half_widths = tree[2]
    node_weighted_pos_sums = tree[3]
    node_particles = tree[4]
    node_children = tree[5]
    next_body = tree[6]

    x, y, z, mass = positions[body_id, 0], positions[body_id,
                                                     1], positions[body_id, 2], masses[body_id]

    ax, ay, az = 0.0, 0.0, 0.0
    stack = np.full(150, -1, dtype=np.int64)

    stack_pointer = 0
    stack[stack_pointer] = 0

    while stack_pointer >= 0:
        node = stack[stack_pointer]
        stack_pointer -= 1

        if node_masses[node] == 0:
            continue

        if node_particles[node] == -1:
            com_x = node_weighted_pos_sums[node, 0] / node_masses[node]
            com_y = node_weighted_pos_sums[node, 1] / node_masses[node]
            com_z = node_weighted_pos_sums[node, 2] / node_masses[node]

            dist_from_com = ((x - com_x)**2 + (y - com_y)
                             ** 2 + (z - com_z)**2)**0.5
            full_width = 2 * node_half_widths[node]

            inside_node = (node_centers[node, 0] + node_half_widths[node]) >= x >= (node_centers[node, 0] - node_half_widths[node]) and (
                node_centers[node, 1] + node_half_widths[node]) >= y >= (node_centers[node, 1] - node_half_widths[node]) and (node_centers[node, 2] + node_half_widths[node]) >= z >= (node_centers[node, 2] - node_half_widths[node])

            if not inside_node and full_width < theta * dist_from_com:
                dx, dy, dz = com_x - x, com_y - y, com_z - z

                dvector = (dx**2, dy**2, dz**2)
                denominator = (
                    dvector[0] + dvector[1] + dvector[2] + eps)**1.5

                ax += (dx / denominator) * (G * node_masses[node])
                ay += (dy / denominator) * (G * node_masses[node])
                az += (dz / denominator) * (G * node_masses[node])
            else:
                for child in range(8):
                    stack_pointer += 1
                    stack[stack_pointer] = node_children[node, child]

        else:
            b = node_particles[node]

            while b != -1:

                px = positions[b, 0]
                py = positions[b, 1]
                pz = positions[b, 2]
                pmass = masses[b]

                if b != body_id:
                    dx, dy, dz = px - x, py - y, pz - z

                    dvector = (dx**2, dy**2, dz**2)
                    denominator = (
                        dvector[0] + dvector[1] + dvector[2] + eps)**1.5

                    ax += (dx / denominator) * (G * pmass)
                    ay += (dy / denominator) * (G * pmass)
                    az += (dz / denominator) * (G * pmass)

                b = next_body[b]

    return (ax, ay, az)


def compute_accelerations_barnes_hut_3d_flat(system, G, eps, theta):
    positions = system.positions
    masses = system.masses
    tree, counter = build_tree(positions, masses)
    node_masses = tree[0]
    centers = tree[1]
    half_widths = tree[2]
    weighted_pos_sums = tree[3]
    particles = tree[4]
    children = tree[5]
    body = tree[6]

    acc_array = np.zeros((len(positions), 3))

    fill_acceleration_array(acc_array, positions,
                            masses, node_masses, centers, half_widths, weighted_pos_sums, particles, children, body, counter, G, eps, theta)

    return acc_array


@njit(parallel=True, cache=True)
def fill_acceleration_array(acc_array, positions, masses, node_masses, centers, half_widths, weighted_pos_sums, particles, children, body, counter, G, eps, theta):
    N = len(positions)
    tree = [node_masses, centers, half_widths,
            weighted_pos_sums, particles, children, body]
    tree_tuple = (tree, counter)
    for i in prange(N):
        ax, ay, az = force_query(
            tree_tuple, positions, masses, i, G, eps, theta)

        acc_array[i, 0] = ax
        acc_array[i, 1] = ay
        acc_array[i, 2] = az
