"""Pure tests for expression-face association (no ComfyUI or MediaPipe required)."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import types
import unittest

try:
    import numpy as np
except ModuleNotFoundError as exc:  # source checkouts may run JS tests before Python requirements are installed
    raise unittest.SkipTest("numpy is not installed") from exc


ROOT = pathlib.Path(__file__).resolve().parents[1]
PKG = "_facerig_testpkg"
pkg = types.ModuleType(PKG)
pkg.__path__ = [str(ROOT)]
sys.modules.setdefault(PKG, pkg)
sys.modules.setdefault(f"{PKG}.video", types.ModuleType(f"{PKG}.video"))
spec = importlib.util.spec_from_file_location(f"{PKG}.expressions", ROOT / "expressions.py")
expressions = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = expressions
spec.loader.exec_module(expressions)


def face(cx: float, cy: float, width: float) -> dict:
    # Geometry only: _pick_face accepts any non-empty landmark list.
    return {
        "pts": [
            ((cx - width / 2) / 200, (cy - width / 3) / 200, 0),
            ((cx + width / 2) / 200, (cy - width / 3) / 200, 0),
            ((cx - width / 2) / 200, (cy + width / 3) / 200, 0),
            ((cx + width / 2) / 200, (cy + width / 3) / 200, 0),
        ],
        "name": f"{cx}:{width}",
    }


class PickFaceTests(unittest.TestCase):
    def state(self):
        return {"centre": None, "velocity": np.zeros(2), "size": 0.0, "missed": 0}

    def test_prefers_identity_continuity_over_nearest_tiny_face(self):
        state = self.state()
        first = face(100, 100, 40)
        expressions._pick_face([first], 200, 200, state)

        subject = face(120, 100, 40)
        crossing_face = face(102, 100, 10)
        chosen = expressions._pick_face([crossing_face, subject], 200, 200, state)

        self.assertIs(chosen[0], subject)

    def test_implausible_jump_becomes_a_gap_instead_of_identity_switch(self):
        state = self.state()
        expressions._pick_face([face(30, 100, 30)], 200, 200, state)
        chosen = expressions._pick_face([face(180, 100, 30)], 200, 200, state)

        self.assertIsNone(chosen)
        self.assertEqual(state["missed"], 1)


if __name__ == "__main__":
    unittest.main()
