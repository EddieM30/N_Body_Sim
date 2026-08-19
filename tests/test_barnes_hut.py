import numpy as np
import pytest
from nbody.barnes_hut import QuadNode
from nbody.system import System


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


def test_quadrant_indexing():
    root = QuadNode(0, 0, 3)

    assert root._quadrant_index(5, 5) == 1
    assert root._quadrant_index(-5, 5) == 0
    assert root._quadrant_index(5, -5) == 3
    assert root._quadrant_index(-5, -5) == 2

    assert root._quadrant_index(0, 5) == 0
