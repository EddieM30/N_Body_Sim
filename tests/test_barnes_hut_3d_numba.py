import numpy as np
from nbody.barnes_hut_3d_numba import create_node, build_tree
from nbody.system import System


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
    expected_counter = 1

    np.testing.assert_equal(tree[1][0], expected_centers)
    np.testing.assert_equal(tree[2][0], expected_half_width)
    np.testing.assert_equal(counter, expected_counter)


def test_build_tree_against_3d_expected_vals():
    system = System(
        [[100, 110, 105], [132, 44, 33], [45, 76, 200]],
        [[1, 6, 3], [4, 3, 2], [8, 1, 2]],
        [3, 2, 1]
    )

    tree, counter = build_tree(system.positions, system.masses)

    expected_centers = [88.5, 77.0, 116.5]
    expected_half_width = 87.675
    expected_counter = 1

    np.testing.assert_equal(tree[1][0], expected_centers)
    np.testing.assert_equal(tree[2][0], expected_half_width)
    np.testing.assert_equal(counter, expected_counter)


def test_insert():
    pass
