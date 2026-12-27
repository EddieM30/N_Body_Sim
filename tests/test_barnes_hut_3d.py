import warnings


import numpy as np
import pytest
from nbody.barnes_hut_3d import OctNode, compute_accelerations_barnes_hut_3d
from nbody.system import System
from nbody.forces import compute_accelerations
from nbody.barnes_hut import QuadNode, compute_accelerations_barnes_hut
from nbody.helper_functions import build_rand_system

# This test solely to compare with 2D version (QuadNode)
SEED = 42


def test_from_system_compute_correct_bounds_2D():

    system = System(
        [[100, 110, 0], [132, 44, 0], [45, 76, 0]],
        [[1, 6, 3], [4, 3, 2], [8, 1, 2]],
        [3, 2, 1]
    )

    root = OctNode.from_system(system)

    assert root.center_x == 88.5
    assert root.center_y == 77.0
    assert root.center_z == 0
    np.testing.assert_allclose(root.half_width, 45.675)


def test_from_system_compute_correct_bounds_3D():
    system = System(
        [[100, 110, 105], [132, 44, 33], [45, 76, 200]],
        [[1, 6, 3], [4, 3, 2], [8, 1, 2]],
        [3, 2, 1]
    )

    root = OctNode.from_system(system)

    assert root.center_x == 88.5
    assert root.center_y == 77.0
    assert root.center_z == 116.5

    np.testing.assert_allclose(root.half_width, 87.675)


def test_quadrant_index():
    root = OctNode(10, 20, 30, 10)

    assert root._quadrant_index(15, 10, 20) == 1
    assert root._quadrant_index(5, 25, 10) == 2
    assert root._quadrant_index(-30, 2, 38) == 4
    assert root._quadrant_index(33, 26, -45) == 3
    assert root._quadrant_index(35, 0, 207) == 5
    assert root._quadrant_index(-33, 33, 65) == 6
    assert root._quadrant_index(31, 23, 75) == 7
    assert root._quadrant_index(10, 20, 30) == 0


def test_subdivide():
    root = OctNode(0, 0, 0, 10)

    root._subdivide()

    assert root.children is not None

    NEF = root.children[7]
    SWB = root.children[0]
    SEF = root.children[5]

    assert NEF.half_width == 5
    assert SWB.half_width == 5
    assert SEF.half_width == 5

    assert NEF.center_x == 5
    assert NEF.center_y == 5
    assert NEF.center_z == 5

    assert SWB.center_x == -5
    assert SWB.center_y == -5
    assert SWB.center_z == -5

    assert SEF.center_x == 5
    assert SEF.center_y == -5
    assert SEF.center_z == 5


def test_insert():
    root = OctNode(0, 0, 0, 10)

    root.insert(5, 5, 0, 1)
    assert len(root.particle) == 1
    assert root.particle == [(5, 5, 0, 1)]

    root.insert(-5, 5, 0, 2)
    assert root.particle == []
    assert root.children[3].particle == [(5, 5, 0, 1)]
    assert root.children[2].particle == [(-5, 5, 0, 2)]

    root.insert(5, 5, 5, 3)
    assert root.particle == []
    assert root.children[7].particle == [(5, 5, 5, 3)]
    assert root.children[3].particle == [(5, 5, 0, 1)]
    assert root.children[2].particle == [(-5, 5, 0, 2)]

    assert root.children[1].particle == []
    assert root.mass == 6
    assert root.weighted_position_sum == [10.0, 30.0, 15.0]


def walk_to_leaf(root, x, y, z):
    # Follows x, y, z down from the root, one _quadrant_index step per level,
    # and returns the leaf it lands in along with the depth

    node = root
    depth = 0
    while all(c is not None for c in node.children):
        node = node.children[node._quadrant_index(x, y, z)]
        depth += 1

    return node, depth


def test_max_depth():
    root = OctNode(0, 0, 0, 10)
    depth_count = 0
    cluster_x = 5
    cluster_y = 5
    cluster_z = 5

    root.insert(cluster_x, cluster_y, cluster_z, 2)
    root.insert(cluster_x, cluster_y, cluster_z, 3)
    root.insert(cluster_x, cluster_y, cluster_z, 1)
    root.insert(1, 1, 1, 2)
    root.insert(-3, 4, 6, 4)

    curr_node = root

    while all(c is not None for c in curr_node.children):
        curr_node = curr_node.children[curr_node._quadrant_index(
            cluster_x, cluster_y, cluster_z)]
        depth_count += 1

    assert OctNode.MAX_DEPTH == 20
    assert depth_count == root.MAX_DEPTH
    assert curr_node.particle == [(cluster_x, cluster_y, cluster_z, 2), (
        cluster_x, cluster_y, cluster_z, 3), (cluster_x, cluster_y, cluster_z, 1)]
    assert root.mass == 12

    # mass * x, mass * y, and mass * z summed over every body, worked out by hand:
    # x: 2*5 + 3*5 + 1*5 + 2*1 + 4(-3) = 20
    # y: 2*5 + 3*5 + 1*5 + 2*1 + 4*4 = 48
    # z: 2*5 + 3*5 + 1*5 + 2*1 + 4*6 = 56
    assert root.weighted_position_sum == [20.0, 48.0, 56.0]

    # The other two bodies each end up alone in their own leaf, so the
    # cluster didn't disturb ordinary insertion
    leaf, depth = walk_to_leaf(root, 1, 1, 1)
    assert leaf.particle == [(1, 1, 1, 2)]

    leaf, depth = walk_to_leaf(root, -3, 4, 6)
    assert leaf.particle == [(-3, 4, 6, 4)]
    assert depth == 1


def test_flat_3d_tree_matches_2d_hand_calculations():
    system = System(
        [[0, 0, 0], [3, 0, 0], [0, 4, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [1, 2, 3]
    )

    expected = [[2/9, 0.1875, 0],
                [-0.1831111, 0.096, 0], [0.048, -0.1265, 0]]

    acc_arr = compute_accelerations_barnes_hut_3d(
        system=system, G=1, eps=1e-20, theta=0)
    np.testing.assert_allclose(acc_arr, expected, atol=1e-6)

    brute_arr = compute_accelerations(
        system=system, G=1, eps=1e-20)
    np.testing.assert_allclose(brute_arr, expected, atol=1e-6)

    np.testing.assert_allclose(acc_arr, brute_arr)


def test_3d_tree_matched_hand_calculations_2():
    system = System(
        [[0, 0, 0], [0, 0, 2]],
        [[0, 0, 0], [0, 0, 0]],
        [1, 3]
    )

    expected_values = [[0, 0, 0.75], [0, 0, -0.25]]

    acc_arr = compute_accelerations_barnes_hut_3d(system, 1, 1e-20, 0)
    np.testing.assert_allclose(acc_arr, expected_values)

    brute_arr = compute_accelerations(system, 1, 1e-20)
    np.testing.assert_allclose(brute_arr, expected_values, atol=1e-6)

    np.testing.assert_allclose(brute_arr, acc_arr)


def test_random_3d_tree_against_brute_calculations():
    system = build_rand_system(100, SEED)

    tree_acc = compute_accelerations_barnes_hut_3d(system, 1, 1e-20, 0)
    brute_acc = compute_accelerations(system, 1, 1e-20)

    err = np.max(np.abs(brute_acc - tree_acc)) / np.max(np.abs(brute_acc))
    assert err < 1e-9


def test_3d_tree_against_2d_tree():
    system = build_rand_system(100, SEED, True)

    frc_arr_3d = compute_accelerations_barnes_hut_3d(system, 1, 1e-20, 1)
    frc_arr_2d = compute_accelerations_barnes_hut(system, 1, 1e-20, 1)

    np.testing.assert_allclose(frc_arr_3d, frc_arr_2d, atol=1e-12)
