import unittest

import jax.numpy as jp
import numpy as np

from robots.swing_path import path_rise


class ClearanceTest(unittest.TestCase):
    def test_supported_rise_and_direction(self):
        x, y = jp.meshgrid(jp.arange(-5, 6)*.1, jp.arange(-4, 5)*.1)
        feet = jp.array([[0, -.2, .0175], [0, .2, .0175]])
        def evaluate(z, yaw=0.):
            scan = jp.stack((x, y, z), axis=-1)
            return path_rise(scan, feet, jp.array([.6, 0]), yaw, 2.)
        ledge = (x >= .2) & (y < -.1)
        np.testing.assert_allclose(evaluate(.13*ledge), [.13, 0])
        np.testing.assert_allclose(evaluate(.20*ledge), [.15, 0])
        np.testing.assert_allclose(evaluate(-.13*ledge), 0)
        np.testing.assert_allclose(evaluate(.13*ledge, np.pi), 0)
        np.testing.assert_allclose(evaluate(.13*((x == .2) & (y == -.2))), 0)
