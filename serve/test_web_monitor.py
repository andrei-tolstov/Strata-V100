"""serve/test_web_monitor.py - GPU cards in Monitor omit Energy and render a shared PCIe rx/tx sparkline.

    python -m unittest serve.test_web_monitor -v
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parent / "web" / "app.js"


def slice_between(src: str, start: str, end: str) -> str:
    a = src.index(start)
    return src[a:src.index(end, a)]


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class WebMonitorGpuCards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = APP.read_text(encoding="utf-8")
        cls.helpers = slice_between(src, "const esc =", "const store =")
        cls.pct = slice_between(src, "const pctText =", "// the prompt reading speed")
        cls.sparks = slice_between(src, "function sparkPaths", "function spark(")
        cls.gpu_cards = slice_between(src, "function gpuCards", "// ---- the machine card")

    def render_cards(self, hw: dict, history: dict, static: dict) -> str:
        js = (
            self.helpers + "\n" + self.pct + "\n" + self.sparks + "\n" + self.gpu_cards +
            f"\nconsole.log(JSON.stringify(gpuCards({json.dumps(hw)}, {json.dumps(history)}, {json.dumps(static)})));"
        )
        out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_energy_removed_and_pcie_sparkline_rendered(self):
        hw = {"gpus": [{
            "index": 0, "util": 42, "mem_used": 16 << 30, "mem_total": 32 << 30,
            "temp": 55, "power": 120, "power_limit": 250, "energy_wh": 123.4,
            "pcie_gen": 3, "pcie_gen_max": 3, "pcie_width": 16,
            "pcie_rx_mb": 100.0, "pcie_tx_mb": 50.0,
        }]}
        history = {
            "gpu0_util": [10, 42],
            "gpu0_mem_used": [16 << 30, 16 << 30],
            "gpu0_temp": [50, 55],
            "gpu0_power": [100, 120],
            "gpu0_pcie_rx_mb": [0, 100],
            "gpu0_pcie_tx_mb": [0, 50],
        }
        html = self.render_cards(hw, history, {"gpu_name": "Tesla V100-PCIE-32GB"})

        self.assertNotIn("Energy", html)
        self.assertNotIn("since driver load", html)
        self.assertIn("PCIe <b>Gen3 x16</b>", html)
        self.assertIn("gpu-pcie__dot", html)

        # Last gpu-spark in the card is the shared PCIe rx/tx sparkline
        sparks = re.findall(r'<svg class="gpu-spark"[^>]*>.*?</svg>', html, flags=re.S)
        self.assertEqual(len(sparks), 5)  # Load, VRAM, Temperature, Power, PCIe
        pcie_svg = sparks[-1]
        self.assertIn("color:var(--st-accent)", pcie_svg)
        self.assertIn("color:var(--st-info)", pcie_svg)

        # Shared Y scale: max(100, 50) = 100 -> rx peaks at y = 30 - 26 = 4.00, tx peaks at y = 30 - 13 = 17.00
        lines = re.findall(r'<path class="line"[^>]*d="([^"]+)"', pcie_svg)
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0], "M0.00,30.00L100.00,4.00")
        self.assertEqual(lines[1], "M0.00,30.00L100.00,17.00")

    def test_pcie_sparkline_handles_missing_or_short_history(self):
        hw = {"gpus": [{
            "index": 0, "util": 0, "mem_used": 0, "mem_total": 32 << 30,
            "temp": 38, "power": 48, "power_limit": 250,
            "pcie_gen": 3, "pcie_gen_max": 3, "pcie_width": 16,
            "pcie_rx_mb": None, "pcie_tx_mb": None,
        }]}
        html = self.render_cards(hw, {"gpu0_pcie_rx_mb": [None], "gpu0_pcie_tx_mb": []}, {"gpu_name": "GPU"})
        sparks = re.findall(r'<svg class="gpu-spark"[^>]*>(.*?)</svg>', html, flags=re.S)
        self.assertEqual(len(sparks), 5)
        self.assertEqual(sparks[-1], "")


if __name__ == "__main__":
    unittest.main()
