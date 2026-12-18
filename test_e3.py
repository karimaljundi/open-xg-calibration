import math
import unittest

import pandas as pd

from extract_360 import NO_DEFENDER_DISTANCE, frame_features, in_triangle
from run_e3 import ARMS, FRAME, make_arm


def player(x, y, teammate=False, keeper=False):
    return {"teammate": teammate, "actor": False, "keeper": keeper, "location": [x, y]}


AREA = [100, 0, 120, 0, 120, 80, 100, 80]


class FrameFeatureTests(unittest.TestCase):
    def test_cone_membership_includes_edges_and_excludes_outside(self):
        shot, left, right = (108, 40), (120, 36), (120, 44)
        self.assertTrue(in_triangle((114, 40), shot, left, right))
        self.assertTrue(in_triangle((120, 38), shot, left, right))  # on the goal line
        self.assertFalse(in_triangle((114, 46), shot, left, right))
        self.assertFalse(in_triangle((104, 40), shot, left, right))  # behind the shooter

    def test_counts_only_visible_outfield_opponents(self):
        frame = {"visible_area": AREA, "freeze_frame": [
            player(114, 40), player(116, 41), player(114, 40, teammate=True),
            player(110, 20), player(119, 40, keeper=True)]}
        row = frame_features((108, 40), frame)
        self.assertEqual(row["defenders_in_cone"], 2)
        self.assertEqual(row["visible_opponents"], 3)
        self.assertAlmostEqual(row["nearest_defender"], 6.0)
        self.assertEqual((row["keeper_missing"], row["defender_missing"]), (0, 0))
        self.assertAlmostEqual(row["keeper_depth"], 1.0)
        self.assertAlmostEqual(row["keeper_off_line"], 0.0)

    def test_keeper_offset_is_perpendicular_to_shot_line(self):
        frame = {"visible_area": AREA, "freeze_frame": [player(117, 43, keeper=True)]}
        row = frame_features((108, 40), frame)
        self.assertAlmostEqual(row["keeper_off_line"], 3.0)
        self.assertEqual(row["defender_missing"], 1)
        self.assertEqual(row["nearest_defender"], NO_DEFENDER_DISTANCE)

    def test_missing_or_degenerate_frames_are_not_usable(self):
        self.assertEqual(frame_features((108, 40), None), {"has_frame": 0, "usable_frame": 0})
        row = frame_features((108, 40), {"visible_area": [1, 2, 3, 4], "freeze_frame": []})
        self.assertEqual((row["has_frame"], row["usable_frame"]), (1, 0))
        row = frame_features((108, 40), {"visible_area": AREA, "freeze_frame": []})
        self.assertEqual((row["keeper_missing"], row["keeper_depth"]), (1, 0.0))


class ArmTests(unittest.TestCase):
    def test_arms_are_nested(self):
        g, a, b = (set(n) | set(c) for n, c in ARMS.values())
        self.assertTrue(g < a < b)
        self.assertEqual(b - a, set(FRAME))

    def test_arm_b_fits_on_mixed_inputs(self):
        numeric, categorical = ARMS["B"]
        rows = pd.DataFrame({c: [0.0, 1.0, 2.0, 3.0] for c in numeric})
        for c in categorical:
            rows[c] = ["x", "y", "x", "y"]
        model = make_arm(numeric, categorical).fit(rows, [0, 1, 0, 1])
        self.assertTrue(all(0 < p < 1 for p in model.predict_proba(rows)[:, 1]))
        self.assertFalse(math.isnan(model[-1].intercept_[0]))


if __name__ == "__main__":
    unittest.main()
