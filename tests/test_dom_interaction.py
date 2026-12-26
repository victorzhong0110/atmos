"""Opt-in DOM/canvas interaction test for index.html.

Default suite stays standard-library only; set ATMOS_TEST_BROWSER=1 (and have
Node 22+ plus Chrome/Chromium available) to run the dependency-free CDP test.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class DomInteractionTest(unittest.TestCase):
    def test_dom_canvas_interaction(self):
        if os.environ.get("ATMOS_TEST_BROWSER") != "1":
            self.skipTest(
                "set ATMOS_TEST_BROWSER=1 to exercise browser DOM/canvas test"
            )
        node = shutil.which("node")
        self.assertIsNotNone(node, "node executable not found on PATH")
        script = ROOT / "tests" / "dom_canvas_interaction.mjs"
        result = subprocess.run(
            [node, str(script)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"browser test failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        lines = [line for line in result.stdout.splitlines() if line.strip()]
        self.assertTrue(lines, "browser test printed no summary")
        summary = json.loads(lines[-1])
        self.assertTrue(summary.get("ok"), summary)
        checks = summary["checks"]
        self.assertEqual(checks["external_requests"], [])
        self.assertEqual(checks["console_errors"], [])
        self.assertEqual(checks["page_exceptions"], [])
        self.assertGreaterEqual(checks["golden_inputs"], 5)
        self.assertLess(checks["max_encode_diff"], 1e-12)
        self.assertGreater(checks["replay_ms"], 0)
        self.assertEqual(checks["resized_canvas"]["dpr"], 2)


if __name__ == "__main__":
    unittest.main()
