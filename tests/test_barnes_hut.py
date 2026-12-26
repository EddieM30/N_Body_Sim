import warnings

import numpy as np
import pytest
from nbody.barnes_hut import QuadNode, compute_accelerations_barnes_hut
from nbody.system import System
from nbody.io import load_system
from nbody.constants import G, eps
from nbody.forces import compute_accelerations


def test_from_system_computes_correct_bounds():
    system = System(
        [[100, 110, 0], [132, 44, 0], [45, 76, 0]],
        [[1, 6, 3], [4, 3, 2], [8, 1, 2]],
        [3, 2, 1]
    )

    root = QuadNode.from_system(system)

    assert root.center_x == 88.5
    assert root.center_y == 77.0
    np.testing.assert_allclose(root.half_width, 45.675)


def test_from_system_raises_on_non_system_input():

    with pytest.raises(TypeError):
        QuadNode.from_system([[[100, 110, 0], [132, 44, 0], [45, 76, 0]],
                              [[1, 6, 3], [4, 3, 2], [8, 1, 2]],
                              [3, 2, 1]])


def test_subdivide():
    root = QuadNode(0, 0, 10)

    root._subdivide()

    assert root.children is not None

    NW = root.children[0]
    NE = root.children[1]
    SW = root.children[2]
    SE = root.children[3]

    assert NW.half_width == 5
    assert NW.center_x == -5
    assert NW.center_y == 5

    assert NE.half_width == 5
    assert NE.center_x == 5
    assert NE.center_y == 5

    assert SW.half_width == 5
    assert SW.center_x == -5
    assert SW.center_y == -5

    assert SE.half_width == 5
    assert SE.center_x == 5
    assert SE.center_y == -5


def test_insert():
    root = QuadNode(0, 0, 10)

    root.insert(5, 5, 1)
    assert len(root.particle) == 1
    assert root.particle == [(5, 5, 1)]

    root.insert(-5, 5, 2)
    assert root.particle == []
    assert root.children[1].particle == [(5, 5, 1)]
    assert root.children[0].particle == [(-5, 5, 2)]

    root.insert(5, -5, 3)
    assert root.particle == []
    assert root.children[1].particle == [(5, 5, 1)]
    assert root.children[0].particle == [(-5, 5, 2)]
    assert root.children[3].particle == [(5, -5, 3)]

    assert root.children[2].particle == []
    assert root.mass == 6
    assert root.weighted_position_sum == [10.0, 0.0]


def test_quadrant_indexing():
    root = QuadNode(0, 0, 3)

    assert root._quadrant_index(5, 5) == 1
    assert root._quadrant_index(-5, 5) == 0
    assert root._quadrant_index(5, -5) == 3
    assert root._quadrant_index(-5, -5) == 2

    assert root._quadrant_index(0, 5) == 0


def walk_to_leaf(root, x, y):
    # Follows (x, y) down from the root, one _quadrant_index step per level,
    # and returns the leaf it lands in along with how deep that leaf is
    node = root
    depth = 0
    while all(c is not None for c in node.children):
        node = node.children[node._quadrant_index(x, y)]
        depth += 1
    return node, depth


def test_max_depth():
    root = QuadNode(0, 0, 10)
    depth_count = 0
    cluster_x = 5
    cluster_y = 5

    root.insert(cluster_x, cluster_y, 2)
    root.insert(cluster_x, cluster_y, 1)
    root.insert(cluster_x, cluster_y, 3)
    root.insert(1, 1, 2)
    root.insert(-5, 5, 10)

    curr_node = root

    while all(c is not None for c in curr_node.children):
        curr_node = curr_node.children[curr_node._quadrant_index(
            cluster_x, cluster_y)]
        depth_count += 1

    assert QuadNode.MAX_DEPTH == 20
    assert depth_count == root.MAX_DEPTH
    assert curr_node.particle == [
        (cluster_x, cluster_y, 2), (cluster_x, cluster_y, 1), (cluster_x, cluster_y, 3)]
    assert root.mass == (2+1+3+2+10)

    # mass * x and mass * y summed over every body, worked out by hand:
    # x: 2*5 + 1*5 + 3*5 + 2*1 + 10*(-5) = -18
    # y: 2*5 + 1*5 + 3*5 + 2*1 + 10*5 = 82
    assert root.weighted_position_sum == [-18.0, 82.0]

    # The other two bodies each end up alone in their own leaf, so the
    # cluster didn't disturb ordinary insertion
    leaf, depth = walk_to_leaf(root, 1, 1)
    assert leaf.particle == [(1, 1, 2)]

    leaf, depth = walk_to_leaf(root, -5, 5)
    assert leaf.particle == [(-5, 5, 10)]
    assert depth == 1


def test_barnes_hut_matches_hand_calculation():
    system = System(
        [[0, 0, 0], [3, 0, 0], [0, 4, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [1, 2, 3]
    )

    expected = [[2/9, 0.1875, 0],
                [-0.1831111, 0.096, 0], [0.048, -0.1265, 0]]

    acc_arr = compute_accelerations_barnes_hut(system, G=1, eps=1e-20, theta=0)
    np.testing.assert_allclose(acc_arr, expected, atol=1e-6)

    brute_arr = compute_accelerations(system=system, G=1, eps=1e-20)
    np.testing.assert_allclose(brute_arr, expected, atol=1e-6)

    np.testing.assert_allclose(acc_arr, brute_arr)


def test_barnes_hut_error_grows_with_theta():
    system = System(
        [[0, 0, 0], [10, 10, 0], [14, 10, 0], [10, 14, 0], [
            14, 14, 0], [12.5, 12, 0], [11, 13, 0], [13, 11, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [
            0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [1, 1, 1, 1, 1, 2, 1, 1]
    )

    brt_frc = compute_accelerations(system=system, G=1, eps=1e-20)

    thta_0 = compute_accelerations_barnes_hut(
        system=system, G=1, eps=1e-20, theta=0)
    thta_01 = compute_accelerations_barnes_hut(
        system=system, G=1, eps=1e-20, theta=0.1)
    thta_025 = compute_accelerations_barnes_hut(
        system=system, G=1, eps=1e-20, theta=0.25)
    thta_05 = compute_accelerations_barnes_hut(
        system=system, G=1, eps=1e-20, theta=0.5)

    np.testing.assert_allclose(brt_frc, thta_0)
    np.testing.assert_allclose(brt_frc, thta_01)

    err_025 = abs(brt_frc[0] - thta_025[0]).max()
    err_05 = abs(brt_frc[0] - thta_05[0]).max()

    assert err_05 > err_025 > 0


def test_body_at_center_of_mass_does_not_divide_by_zero():
    # The body at (12, 12) sits exactly on the cluster's center of mass, so
    # when it queries a node that holds the cluster, its distance to that
    # node's center of mass is 0. That used to divide by zero.
    positions = [[0, 0, 0], [10, 10, 0], [14, 10, 0], [10, 14, 0],
                 [14, 14, 0], [12, 12, 0], [11, 13, 0], [13, 11, 0]]
    velocities = [[0, 0, 0]] * 8
    masses = [1, 1, 1, 1, 1, 2, 1, 1]
    system = System(positions, velocities, masses)

    brute = compute_accelerations(system=system, G=1, eps=1e-20)

    # Warnings become errors, since NumPy floats turn the division into inf
    # with a RuntimeWarning instead of raising
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tree = compute_accelerations_barnes_hut(
            system=system, G=1, eps=1e-20, theta=0.1)

    np.testing.assert_allclose(tree, brute)

    # Same situation with plain Python floats, where the old code raised
    # ZeroDivisionError instead of warning
    root = QuadNode(0, 0, 20)
    for x, y, mass in [(10.0, 10.0, 1.0), (14.0, 10.0, 1.0),
                       (10.0, 14.0, 1.0), (14.0, 14.0, 1.0),
                       (12.0, 12.0, 2.0), (11.0, 13.0, 1.0),
                       (13.0, 11.0, 1.0)]:
        root.insert(x, y, mass)

    # Must not raise; the exact value isn't the point of this check
    root.force_traversal(12.0, 12.0, 2.0, 1.0, 1e-20, 0.5)


def test_barnes_hut_self_approximation():
    system = System([[0, 0, 0], [10, 10, 0], [11, 10, 0], [10, 11, 0], [11, 11, 0]],
                    [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
                    [1, 1, 1, 1, 1])

    brt_frc = compute_accelerations(system=system, G=1, eps=1e-20)
    barns_frc = compute_accelerations_barnes_hut(
        system=system, G=1, eps=1e-20, theta=1.0)

    err1 = abs(barns_frc[0] - brt_frc[0]).max()

    assert err1 < 1e-3
    assert err1 > 0

    err2 = abs(barns_frc[1:] - brt_frc[1:]).max()

    assert err2 < 1e-12
