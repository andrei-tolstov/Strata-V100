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
        cls.pct = slice_between(src, "const pctText =", "const reqPrefill =")
        cls.sparks = slice_between(src, "function sparkPaths", "function spark(")
        cls.gpu_cards = slice_between(src, "function gpuCards", "const lastOf =")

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

    def test_pcie_sparkline_skips_all_null_series_and_handles_asymmetric_tx_and_multi_gpu(self):
        # All-null series of length >= 2 must render empty SVG instead of flat zero lines
        hw_null = {"gpus": [{
            "index": 0, "util": 0, "mem_used": 0, "mem_total": 32 << 30,
            "temp": 40, "power": 50, "power_limit": 250,
            "pcie_gen": 1, "pcie_gen_max": 3, "pcie_width": 16,
            "pcie_rx_mb": None, "pcie_tx_mb": None,
        }]}
        html_null = self.render_cards(
            hw_null,
            {"gpu0_pcie_rx_mb": [None, None, None], "gpu0_pcie_tx_mb": [None, None]},
            {"gpu_name": "GPU"},
        )
        self.assertIn("idle Gen1", html_null)
        sparks_null = re.findall(r'<svg class="gpu-spark"[^>]*>(.*?)</svg>', html_null, flags=re.S)
        self.assertEqual(sparks_null[-1], "")

        # Multi-GPU isolation + tx > rx shared scale + asymmetric single series
        hw_multi = {"gpus": [
            {
                "index": 0, "util": 10, "mem_used": 1 << 30, "mem_total": 32 << 30,
                "temp": 45, "power": 80, "power_limit": 250,
                "pcie_gen": 3, "pcie_gen_max": 3, "pcie_width": 16,
                "pcie_rx_mb": 25.0, "pcie_tx_mb": 100.0,
            },
            {
                "index": 1, "util": 20, "mem_used": 2 << 30, "mem_total": 32 << 30,
                "temp": 50, "power": 90, "power_limit": 250,
                "pcie_gen": 3, "pcie_gen_max": 3, "pcie_width": 16,
                "pcie_rx_mb": 50.0, "pcie_tx_mb": None,
            },
        ]}
        history_multi = {
            "gpu0_pcie_rx_mb": [0, 25],
            "gpu0_pcie_tx_mb": [0, 100],
            "gpu1_pcie_rx_mb": [0, 50],
            "gpu1_pcie_tx_mb": [None, None],
        }
        html_multi = self.render_cards(hw_multi, history_multi, {"gpu_name": "V100-A + V100-B"})
        sparks_multi = re.findall(r'<svg class="gpu-spark"[^>]*>.*?</svg>', html_multi, flags=re.S)
        self.assertEqual(len(sparks_multi), 10)  # 5 per GPU
        # GPU 0: max(25, 100) = 100 -> rx peaks at 30 - 6.5 = 23.50, tx peaks at 4.00
        g0_lines = re.findall(r'<path class="line"[^>]*d="([^"]+)"', sparks_multi[4])
        self.assertEqual(g0_lines, ["M0.00,30.00L100.00,23.50", "M0.00,30.00L100.00,4.00"])
        # GPU 1: only rx has finite values -> 1 path peaking at 4.00
        g1_lines = re.findall(r'<path class="line"[^>]*d="([^"]+)"', sparks_multi[9])
        self.assertEqual(g1_lines, ["M0.00,30.00L100.00,4.00"])


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class WebMonitorPrefill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = APP.read_text(encoding="utf-8")
        cls.fn = slice_between(cls.src, "function windowPrefill", "function sparkPaths")

    def eval_window_prefill(self, reqs: list[dict]) -> float | None:
        js = self.fn + f"\nconsole.log(JSON.stringify(windowPrefill({json.dumps(reqs)})));"
        out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_window_prefill_is_token_weighted(self):
        reqs = [
            {"prompt_tokens": 188863, "reused": 188778, "prompt_ms": 4059.3},   # 85 tok @ 20.9 t/s
            {"prompt_tokens": 467481, "reused": 0, "prompt_ms": 312367.2},      # 467481 tok @ 1496.6 t/s
            {"prompt_tokens": 188468, "reused": 188443, "prompt_ms": 721.5},    # 25 tok @ 34.7 t/s
            {"prompt_tokens": 185222, "reused": 169972, "prompt_ms": 11095.1},  # 15250 tok @ 1374.5 t/s
        ]
        got = self.eval_window_prefill(reqs)
        expected = (85 + 467481 + 25 + 15250) / ((4059.3 + 312367.2 + 721.5 + 11095.1) / 1000.0)
        self.assertIsNotNone(got)
        self.assertAlmostEqual(got, expected, places=4)
        self.assertGreater(got, 1400.0)

    def test_window_prefill_handles_empty_and_all_cached(self):
        self.assertIsNone(self.eval_window_prefill([]))
        self.assertIsNone(self.eval_window_prefill([{"prompt_tokens": 1000, "reused": 1000, "prompt_ms": 120.0}]))
        self.assertIsNone(self.eval_window_prefill([{"prompt_tokens": 1000, "reused": 0, "prompt_ms": 0}]))

    def test_live_prefill_only_shown_while_reading(self):
        self.assertIn('const livePrefill = live.state === "reading" ? live.prefill_tok_s_mean : null;', self.src)
        self.assertIn("const winPrefill = windowPrefill(win);", self.src)


if __name__ == "__main__":
    unittest.main()
