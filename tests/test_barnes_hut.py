import numpy as np
import pytest
from nbody.barnes_hut import QuadNode
from nbody.system import System
from nbody.io import load_system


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
