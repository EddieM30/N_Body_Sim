import pytest
import numpy as np
from nbody.barnes_hut_3d_numba import create_node, build_tree, compute_accelerations_barnes_hut_3d_flat
from nbody.system import System
from nbody.helper_functions import build_rand_system
from nbody.forces import compute_accelerations
from nbody.barnes_hut_3d import compute_accelerations_barnes_hut_3d
import nbody.barnes_hut_3d_numba as tree_module


def test_create_node():
    capacity = 10
    center_x, center_y, center_z, half_width = 0, 1, 2, 10
    masses = np.ones(capacity)
    half_widths = np.zeros(capacity)
    particles = np.zeros(capacity, dtype=np.int64)
    centers = np.zeros((capacity, 3))
    weighted_pos_sums = np.ones((capacity, 3))
    children = np.zeros((capacity, 8,), dtype=np.int64)
    counter = np.zeros(1, dtype=np.int64)

    node = create_node(center_x, center_y, center_z, half_width, masses,
                       centers, half_widths, weighted_pos_sums, particles, children, counter)

    assert node == 0
    assert counter[0] == 1
    assert masses[0] == 0.0
    np.testing.assert_equal(centers[0], [0, 1, 2])
    assert half_widths[0] == 10
    assert all(c == -1 for c in children[0])
    assert particles[0] == -1
    np.testing.assert_equal(weighted_pos_sums[0], [0, 0, 0])

    node = create_node(center_x, center_y, center_z, half_width, masses,
                       centers, half_widths, weighted_pos_sums, particles, children, counter)

    assert node == 1
    assert counter[0] == 2


def test_create_node_allocation_size():
    capacity = 2

    center_x, center_y, center_z, half_width = 0, 1, 2, 10
    masses = np.ones(capacity)
    half_widths = np.zeros(capacity)
    particles = np.zeros(capacity, dtype=np.int64)
    centers = np.zeros((capacity, 3))
    weighted_pos_sums = np.ones((capacity, 3))
    children = np.zeros((capacity, 8,), dtype=np.int64)
    counter = np.zeros(1, dtype=np.int64)

    node = create_node(center_x, center_y, center_z, half_width, masses,
                       centers, half_widths, weighted_pos_sums, particles, children, counter)

    assert node == 0
    assert counter[0] == 1

    node = create_node(center_x, center_y, center_z, half_width, masses,
                       centers, half_widths, weighted_pos_sums, particles, children, counter)

    assert node == 1
    assert counter[0] == 2

    node = create_node(center_x, center_y, center_z, half_width, masses,
                       centers, half_widths, weighted_pos_sums, particles, children, counter)

    assert node == -1
    assert counter[0] == 2


def test_build_tree_against_planar_expected_vals():
    system = System(
        [[0, 0, 0], [3, 0, 0], [0, 4, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [1, 2, 3]
    )

    tree, counter = build_tree(system.positions, system.masses)

    expected_centers = [1.5, 2.0, 0.0]
    expected_half_width = 2.1

    np.testing.assert_equal(tree[1][0], expected_centers)
    np.testing.assert_equal(tree[2][0], expected_half_width)
    assert (counter[0] - 1) % 8 == 0


def test_build_tree_against_3d_expected_vals():
    system = System(
        [[100, 110, 105], [132, 44, 33], [45, 76, 200]],
        [[1, 6, 3], [4, 3, 2], [8, 1, 2]],
        [3, 2, 1]
    )

    tree, counter = build_tree(system.positions, system.masses)

    expected_centers = [88.5, 77.0, 116.5]
    expected_half_width = 87.675

    np.testing.assert_equal(tree[1][0], expected_centers)
    np.testing.assert_equal(tree[2][0], expected_half_width)
    assert (counter[0] - 1) % 8 == 0


def test_build_tree_one_body():
    system = System(
        [[1, 1, 1]],
        [[0, 0, 0]],
        [3]
    )

    node_id = 0
    body_id = 0

    tree, counter = build_tree(system.positions, system.masses)
    node_particles = tree[4]
    node_masses = tree[0]
    weighted_pos_sums = tree[3]

    assert node_particles[node_id] == body_id

    assert node_masses[node_id] == system.masses[body_id]

    assert counter[0] == 1

    assert weighted_pos_sums[node_id, 0] == 3
    assert weighted_pos_sums[node_id, 1] == 3
    assert weighted_pos_sums[node_id, 2] == 3


def test_build_tree_two_body():
    # Opposite corners of the bounding box: body 0 lands in octant 0 (node 1),
    # body 1 in octant 7 (node 8), because the root's children are created in
    # octant order right after the root.
    system = System(
        [[1, 1, 1], [9, 9, 9]],
        [[0, 0, 0], [0, 0, 0]],
        [3, 2]
    )

    tree, counter = build_tree(system.positions, system.masses)

    node_masses = tree[0]
    weighted_pos_sums = tree[3]
    node_particles = tree[4]
    node_children = tree[5]

    assert counter[0] == 9

    assert node_particles[0] == -1
    assert node_particles[1] == 0
    assert node_particles[8] == 1
    for node in range(2, 8):
        assert node_particles[node] == -1
        assert node_masses[node] == 0

    np.testing.assert_equal(node_children[0], [1, 2, 3, 4, 5, 6, 7, 8])

    assert node_masses[0] == 5
    assert node_masses[1] == 3
    assert node_masses[8] == 2

    np.testing.assert_equal(weighted_pos_sums[0], [21, 21, 21])
    np.testing.assert_equal(weighted_pos_sums[1], [3, 3, 3])
    np.testing.assert_equal(weighted_pos_sums[8], [18, 18, 18])


def build_close_pair_tree():
    # Two bodies very close together plus one far away. The far body makes the
    # root large, so the close pair shares an octant for about ten levels.
    # 8 nodes per body is far too small, so build_tree has to retry.
    system = System(
        [[1, 1, 1], [1.1, 1.1, 1.1], [100, 100, 100]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [3, 2, 1]
    )
    tree, counter = build_tree(system.positions, system.masses)
    return system, tree, counter


def test_close_pair_tree_retries_with_more_capacity():
    system, tree, counter = build_close_pair_tree()

    initial_capacity = 8 * len(system.masses)

    assert len(tree[0]) > initial_capacity
    assert counter[0] > initial_capacity
    assert (counter[0] - 1) % 8 == 0
    assert counter[0] <= len(tree[0])


def test_close_pair_tree_places_every_body_once():
    system, tree, counter = build_close_pair_tree()
    node_particles = tree[4]

    placed = node_particles[node_particles != -1]

    assert sorted(placed) == [0, 1, 2]


def test_close_pair_leaves_hold_their_body():
    system, tree, counter = build_close_pair_tree()
    node_masses = tree[0]
    node_centers = tree[1]
    node_half_widths = tree[2]
    node_particles = tree[4]

    for body in range(3):
        leaf = np.flatnonzero(node_particles == body)[0]

        assert node_masses[leaf] == system.masses[body]
        offset = np.abs(system.positions[body] - node_centers[leaf])
        assert np.all(offset <= node_half_widths[leaf])


def test_close_pair_internal_nodes_hold_no_body():
    system, tree, counter = build_close_pair_tree()
    node_particles = tree[4]
    node_children = tree[5]

    for node in range(counter[0]):
        if np.any(node_children[node] != -1):
            assert node_particles[node] == -1


def test_close_pair_root_totals():
    system, tree, counter = build_close_pair_tree()
    node_masses = tree[0]
    weighted_pos_sums = tree[3]

    expected_weighted = np.sum(
        system.masses[:, None] * system.positions, axis=0)

    assert node_masses[0] == np.sum(system.masses)
    np.testing.assert_allclose(weighted_pos_sums[0], expected_weighted)


def test_close_pair_parent_equals_sum_of_children():
    system, tree, counter = build_close_pair_tree()
    node_masses = tree[0]
    weighted_pos_sums = tree[3]
    node_children = tree[5]

    for node in range(counter[0]):
        kids = node_children[node][node_children[node] != -1]
        if len(kids) == 0:
            continue

        assert np.isclose(node_masses[node], np.sum(node_masses[kids]))
        np.testing.assert_allclose(
            weighted_pos_sums[node], np.sum(weighted_pos_sums[kids], axis=0))


def test_max_depth():
    system = System([[1, 1, 1], [1, 1, 1], [1, 1, 1], [50, 50, 50]],
                    [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
                    [3, 2, 1, 4])

    tree, counter = build_tree(system.positions, system.masses)
    node_masses = tree[0]
    node_weighted_pos_sums = tree[3]
    node_children = tree[5]
    node_particles = tree[4]
    next_body = tree[6]
    node_half_widths = tree[2]

    assert node_particles[153] == 2
    assert next_body[2] == 1
    assert next_body[1] == 0

    assert node_masses[153] == 6
    assert node_masses[0] == 10

    for axis in range(3):
        assert node_weighted_pos_sums[0, axis] == 206

    expected = 25.7
    for i in range(1, 21):
        expected = expected / 2

    np.testing.assert_allclose(node_half_widths[153], expected, atol=1e-6)

    assert counter[0] == 1 + (20 * 8)

    assert len(tree[0]) > 8 * 4


def test_raises_on_over_capacity(monkeypatch):
    monkeypatch.setattr(tree_module, "MAX_DEPTH", 100)
    system = System([[1, 1, 1], [1, 1, 1]],
                    [[0, 0, 0], [0, 0, 0]],
                    [2, 3])
    with pytest.raises(RuntimeError):
        build_tree(system.positions, system.masses)


def test_compute_accelerations_barnes_hut_3d_flat_exact():
    system = build_rand_system(100, 42)

    brute_arr = compute_accelerations(system, 1, 1e-20)
    barnes_arr = compute_accelerations_barnes_hut_3d_flat(
        system, 1, 1e-20, 0)

    np.testing.assert_allclose(brute_arr, barnes_arr)


def test_compute_accelerations_barnes_hut_3d_flat_nonzero_theta():
    system = build_rand_system(100, 42)

    flat_barnes = compute_accelerations_barnes_hut_3d_flat(
        system, 1, 1e-20, 0.1)
    barnes_tree = compute_accelerations_barnes_hut_3d(system, 1, 1e-20, 0.1)

    np.testing.assert_allclose(flat_barnes, barnes_tree)


def test_hand_calculated_three_body_planar():
    system = System([[0, 0, 0], [3, 0, 0], [0, 4, 0]],
                    [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                    [1, 2, 3])
    expected_acc = [[2/9, 0.1875, 0],
                    [-0.1831111, 0.096, 0], [0.048, -0.1265, 0]]
    flat_barnes = compute_accelerations_barnes_hut_3d_flat(system, 1, 1e-20, 0)


def test_hand_calculated_two_body_z_axis():
    system = System([[0, 0, 0], [0, 0, 2]], [[0, 0, 0], [0, 0, 0]], [1, 3])

    expected_acc = [[0, 0, 0.75], [0, 0, -0.25]]

    flat_barnes = compute_accelerations_barnes_hut_3d_flat(system, 1, 1e-20, 0)


def test_force_query_identical_position():
    system = System([[1, 1, 1], [1, 1, 1], [1, 1, 1], [50, 50, 50]],
                    [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
                    [3, 2, 1, 4])

    flat_barnes = compute_accelerations_barnes_hut_3d_flat(
        system, 1, 1e-20, 0)
    brute = compute_accelerations(system, 1, 1e-20)
    assert np.isfinite(flat_barnes).all()
    np.testing.assert_allclose(brute, flat_barnes)


def test_force_query_lone_body():
    system = System([[3, 2, 7]],
                    [[0, 0, 0]],
                    [2])

    flat_barnes = compute_accelerations_barnes_hut_3d_flat(
        system, 1, 1e-20, 0.5)

    assert flat_barnes.shape == (1, 3)

    for i in range(3):
        assert flat_barnes[0, i] == 0
