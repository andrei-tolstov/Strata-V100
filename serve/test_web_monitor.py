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
        cls.chart = slice_between(src, "function axisAge", "function chart(")
        cls.gpu_cards = slice_between(src, "function gpuCards", "const lastOf =")

    def render_cards(self, hw: dict, history: dict, static: dict) -> str:
        js = (
            self.helpers + "\n" + self.pct + "\n" + self.sparks + "\n" + self.gpu_cards +
            f"\nconsole.log(JSON.stringify(gpuCards({json.dumps(hw)}, {json.dumps(history)}, {json.dumps(static)})));"
        )
        out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def render_pcie_chart(self, rx: list, tx: list, w: int = 600, h: int = 120) -> str:
        series = [
            {"values": rx, "color": "var(--st-accent)", "axis": "left"},
            {"values": tx, "color": "var(--st-info)", "axis": "right"},
        ]
        js = (
            self.helpers + "\n" + self.chart +
            f"\nconsole.log(JSON.stringify(chartMarkup({w}, {h}, {json.dumps(series)})));"
        )
        out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_energy_removed_and_pcie_dual_axis_chart_rendered(self):
        hw = {"gpus": [{
            "index": 0, "util": 42, "mem_used": 16 << 30, "mem_total": 32 << 30,
            "temp": 55, "power": 120, "power_limit": 250, "energy_wh": 123.4,
            "pcie_gen": 3, "pcie_gen_max": 3, "pcie_width": 16,
            "pcie_rx_mb": 100.0, "pcie_tx_mb": 20.0,
        }]}
        history = {
            "gpu0_util": [10, 42],
            "gpu0_mem_used": [16 << 30, 16 << 30],
            "gpu0_temp": [50, 55],
            "gpu0_power": [100, 120],
            "gpu0_pcie_rx_mb": [0, 100],
            "gpu0_pcie_tx_mb": [0, 20],
        }
        html = self.render_cards(hw, history, {"gpu_name": "Tesla V100-PCIE-32GB"})

        self.assertNotIn("Energy", html)
        self.assertNotIn("since driver load", html)
        self.assertIn("PCIe <b>Gen3 x16</b>", html)
        self.assertIn("gpu-pcie__dot", html)
        self.assertIn('id="chart-pcie-0"', html)
        self.assertIn('class="chart gpu-pcie-chart"', html)
        sparks = re.findall(r'<svg class="gpu-spark"[^>]*>.*?</svg>', html, flags=re.S)
        self.assertEqual(len(sparks), 4)  # Load, VRAM, Temperature, Power

        # Dual-axis chart: independent left (rx, accent) and right (tx, info) Y scales
        svg = self.render_pcie_chart([0, 1000], [0, 20])
        left_ticks = re.findall(r'<text class="axis" style="fill:var\(--st-accent\)"[^>]*>([^<]+)</text>', svg)
        right_ticks = re.findall(r'<text class="axis" style="fill:var\(--st-info\)"[^>]*>([^<]+)</text>', svg)
        self.assertEqual(len(left_ticks), 5)
        self.assertEqual(len(right_ticks), 5)
        # Right scale is independent of left scale (max 20 * 1.06 = 21.2, not 1060)
        self.assertNotEqual(left_ticks[-1], right_ticks[-1])
        lines = re.findall(r'<path class="chart-line" style="stroke:([^"]+)" d="([^"]+)"', svg)
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0][0], "var(--st-accent)")
        self.assertEqual(lines[1][0], "var(--st-info)")
        # Both curves peak at the same normalized Y (1 / 1.06 of plot height) because each has its own axis
        y_rx_peak = lines[0][1].split("L")[-1].split(",")[1]
        y_tx_peak = lines[1][1].split("L")[-1].split(",")[1]
        self.assertEqual(y_rx_peak, y_tx_peak)

    def test_pcie_chart_handles_missing_or_short_history(self):
        self.assertEqual(self.render_pcie_chart([None], []), "")
        self.assertEqual(self.render_pcie_chart([None, None, None], [None, None]), "")

    def test_pcie_chart_handles_asymmetric_single_series_and_multi_gpu(self):
        # Asymmetric: rx has data, tx is all null -> left axis only, 1 curve
        svg_asym = self.render_pcie_chart([0, 50], [None, None])
        self.assertEqual(len(re.findall(r'fill:var\(--st-accent\)', svg_asym)), 5)
        self.assertEqual(len(re.findall(r'fill:var\(--st-info\)', svg_asym)), 0)
        self.assertEqual(len(re.findall(r'<path class="chart-line"', svg_asym)), 1)

        # Multi-GPU cards emit distinct chart IDs
        hw_multi = {"gpus": [
            {"index": 0, "util": 10, "mem_used": 1 << 30, "mem_total": 32 << 30, "temp": 45, "power": 80, "power_limit": 250,
             "pcie_gen": 3, "pcie_gen_max": 3, "pcie_width": 16, "pcie_rx_mb": 25.0, "pcie_tx_mb": 100.0},
            {"index": 1, "util": 20, "mem_used": 2 << 30, "mem_total": 32 << 30, "temp": 50, "power": 90, "power_limit": 250,
             "pcie_gen": 1, "pcie_gen_max": 3, "pcie_width": 16, "pcie_rx_mb": 50.0, "pcie_tx_mb": None},
        ]}
        html_multi = self.render_cards(hw_multi, {}, {"gpu_name": "V100-A + V100-B"})
        self.assertIn("idle Gen1", html_multi)
        self.assertIn('id="chart-pcie-0"', html_multi)
        self.assertIn('id="chart-pcie-1"', html_multi)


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
        self.assertIn("Prefill <b>${rate(livePrefill ?? (last ? reqPrefill(last) : null))}</b>", self.src)


if __name__ == "__main__":
    unittest.main()
