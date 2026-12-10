import math
import unittest

from extract_shots import shot_geometry


class ShotGeometryTests(unittest.TestCase):
    def test_shot_recorded_beyond_goal_line(self):
        # StatsBomb match 3938638, event 0f0070e2-3143-4ae0-8065-a77fd54c2084.
        distance, angle = shot_geometry(120.1, 0.8)
        self.assertAlmostEqual(distance, 39.200127550812894)
        self.assertAlmostEqual(angle, 0.00052609076789145)

    def test_central_opening_is_wider_at_the_same_depth(self):
        _, central = shot_geometry(108, 40)
        _, wide = shot_geometry(108, 4)
        self.assertAlmostEqual(central, 2 * math.atan(4 / 12))
        self.assertGreater(central, wide)

    def test_on_goal_line(self):
        for y, opening in [(35, 0), (36, math.pi / 2), (40, math.pi), (44, math.pi / 2)]:
            with self.subTest(y=y):
                self.assertAlmostEqual(shot_geometry(120, y)[1], opening)
