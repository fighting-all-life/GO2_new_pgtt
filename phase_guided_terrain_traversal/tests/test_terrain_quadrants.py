import unittest

import mujoco
import numpy as np

from deploy.cpu_heightmap.heightmap import create_sensor_matrix
from robots.terrain_quadrants import foot_quadrants


class QuadrantTest(unittest.TestCase):
    def test_four_feet_and_center_lines(self):
        for yaw in (0, np.pi / 2):
            for index, (x, y) in enumerate(((.2, -.1), (.2, .1), (-.2, -.1),
                                            (-.2, .1), (.2, 0), (0, -.1))):
                with self.subTest(yaw=yaw, point=(x, y)):
                    wx = x*np.cos(yaw) - y*np.sin(yaw)
                    wy = x*np.sin(yaw) + y*np.cos(yaw)
                    model = mujoco.MjModel.from_xml_string(f'''
                        <mujoco><worldbody>
                        <geom type="plane" size="2 2 .01"/>
                        <geom type="box" pos="{wx} {wy} .05" size=".03 .03 .05"/>
                        </worldbody></mujoco>''')
                    data = mujoco.MjData(model)
                    mujoco.mj_forward(model, data)
                    grid = create_sensor_matrix(model, data, [0, 0, .28], yaw,
                                                dist_x=.1, dist_y=.1,
                                                num_heightscans=11, num_widthscans=9)
                    q = foot_quadrants(grid[..., 2])
                    self.assertTrue(all(v.shape == (5, 4) for v in q))
                    expected = np.zeros(4)
                    if index < 4:
                        expected[index] = .1
                    np.testing.assert_allclose([v.max()-v.min() for v in q], expected,
                                               atol=1e-7)
                    if index == 0:
                        self.assertAlmostEqual(foot_quadrants(grid[..., 2], True)[0].max(), 0)
