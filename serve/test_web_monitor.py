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


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class WebMonitorNumaAndQpi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = APP.read_text(encoding="utf-8")
        cls.helpers = slice_between(src, "const esc =", "const store =")
        cls.pct = slice_between(src, "const pctText =", "const reqPrefill =")
        cls.sparks = slice_between(src, "function sparkPaths", "function spark(")
        cls.sys_metrics = slice_between(src, "const lastOf =", "// ---- the L3 conversation disk cache")

    def render_sys(self, hw: dict, static: dict, history: dict) -> str:
        js = (
            'const icon = (n, c) => `<svg class="${c}" data-icon="${n}"></svg>`;\n' +
            self.helpers + "\n" + self.pct + "\n" + self.sparks + "\n" + self.sys_metrics +
            f"\nconsole.log(JSON.stringify(sysMetrics({json.dumps(hw)}, {json.dumps(static)}, {json.dumps(history)})));"
        )
        out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_single_socket_hides_numa_ram_and_qpi(self):
        hw = {"cpu": 25.0, "ram_used": 16 << 30, "ram_total": 64 << 30,
              "disk_read_mb": 1.2, "disk_write_mb": 0.4}
        st = {"sockets": 1, "numa_nodes": 1, "cores": 8, "threads": 16}
        html = self.render_sys(hw, st, {"cpu": [20, 25], "ram_used": [16 << 30, 16 << 30]})
        self.assertIn("System RAM", html)
        self.assertNotIn("NUMA 0 RAM", html)
        self.assertNotIn('id="chart-qpi"', html)

    def test_dual_socket_renders_numa_ram_tiles_and_qpi_chart(self):
        hw = {
            "cpu": 40.0,
            "ram_used": 120 << 30, "ram_total": 256 << 30,
            "numa_ram": [
                {"node": 0, "used": 64 << 30, "total": 128 << 30},
                {"node": 1, "used": 56 << 30, "total": 128 << 30},
            ],
            "qpi_rx_mb": 1250.0, "qpi_tx_mb": 840.0,
            "disk_read_mb": 10.0, "disk_write_mb": 2.0,
        }
        st = {"sockets": 2, "numa_nodes": 2, "cores": 36, "threads": 72,
              "qpi_kind": "QPI", "qpi_links": 2}
        hist = {
            "cpu": [30, 40],
            "ram_used": [110 << 30, 120 << 30],
            "numa0_ram_used": [60 << 30, 64 << 30],
            "numa1_ram_used": [50 << 30, 56 << 30],
            "qpi_rx_mb": [0, 1250.0],
            "qpi_tx_mb": [0, 840.0],
        }
        html = self.render_sys(hw, st, hist)
        self.assertIn("2 sockets · 36 cores · 72 threads", html)
        self.assertIn("NUMA 0 RAM", html)
        self.assertIn("NUMA 1 RAM", html)
        self.assertRegex(html, r"64[.,]0<small>GB</small>")
        self.assertRegex(html, r"56[.,]0<small>GB</small>")
        self.assertIn("QPI <b>2 links</b>", html)
        self.assertIn('id="chart-qpi"', html)
        self.assertRegex(html, r"1[\s,.]?250 MB/s")
        self.assertIn("840 MB/s", html)

    def test_dual_socket_shows_qpi_note_when_counters_unavailable(self):
        hw = {"cpu": 10.0, "ram_used": 32 << 30, "ram_total": 128 << 30}
        st = {"sockets": 2, "numa_nodes": 2, "cores": 24, "threads": 48,
              "qpi_kind": "UPI", "qpi_links": 3,
              "qpi_note": "UPI counters need root/CAP_PERFMON or kernel.perf_event_paranoid <= 0"}
        html = self.render_sys(hw, st, {})
        self.assertIn("UPI <b>3 links</b>", html)
        self.assertIn('id="chart-qpi"', html)
        self.assertIn("perf_event_paranoid", html)

    def test_dual_socket_without_qpi_pmu_hides_qpi_chart(self):
        hw = {
            "cpu": 20.0,
            "ram_used": 64 << 30, "ram_total": 256 << 30,
            "numa_ram": [
                {"node": 0, "used": 32 << 30, "total": 128 << 30},
                {"node": 1, "used": 32 << 30, "total": 128 << 30},
            ],
        }
        st = {"sockets": 2, "numa_nodes": 2}
        html = self.render_sys(hw, st, {})
        self.assertIn("2 sockets", html)
        self.assertNotIn("2 sockets ·", html)
        self.assertIn("NUMA 0 RAM", html)
        self.assertIn("NUMA 1 RAM", html)
        self.assertNotIn('id="chart-qpi"', html)


class TelemetryNumaAndQpi(unittest.TestCase):
    def test_numa_ram_parses_linux_sysfs(self):
        import tempfile
        from serve.telemetry import _numa_ram

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Single node -> returns None
            n0 = root / "node0"
            n0.mkdir()
            (n0 / "meminfo").write_text(
                "Node 0 MemTotal:       134217728 kB\n"
                "Node 0 MemFree:         33554432 kB\n"
                "Node 0 Active(file):    16777216 kB\n"
                "Node 0 Inactive(file):  16777216 kB\n"
                "Node 0 SReclaimable:     4194304 kB\n",
                encoding="utf-8",
            )
            self.assertIsNone(_numa_ram(str(root)))

            # Add second node (using FilePages - Shmem fallback)
            n1 = root / "node1"
            n1.mkdir()
            (n1 / "meminfo").write_text(
                "Node 1 MemTotal:       134217728 kB\n"
                "Node 1 MemFree:         67108864 kB\n"
                "Node 1 FilePages:       20971520 kB\n"
                "Node 1 Shmem:            4194304 kB\n"
                "Node 1 SReclaimable:     4194304 kB\n",
                encoding="utf-8",
            )
            got = _numa_ram(str(root))
            self.assertIsNotNone(got)
            self.assertEqual(len(got), 2)
            # Node 0: 128 GiB total - (32 + 16 + 16 + 4 = 68 GiB avail) = 60 GiB used
            self.assertEqual(got[0]["node"], 0)
            self.assertEqual(got[0]["total"], 128 << 30)
            self.assertEqual(got[0]["used"], 60 << 30)
            # Node 1: 128 GiB total - (64 + (20 - 4) + 4 = 84 GiB avail) = 44 GiB used
            self.assertEqual(got[1]["node"], 1)
            self.assertEqual(got[1]["total"], 128 << 30)
            self.assertEqual(got[1]["used"], 44 << 30)

    def test_qpi_reader_computes_qpi_and_upi_throughput(self):
        import tempfile
        from serve.telemetry import _QpiReader

        for kind, prefix, ev_name, ev_spec, expected_cfg, bpf in (
            ("QPI", "uncore_qpi", "txl_flits_g0.data", "event=0x00,umask=0x02", 0x0200, 8.0),
            ("UPI", "uncore_upi", "txl_flits_all_data", "event=0x02,umask=0x0f", 0x0F02, 64.0 / 9.0),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for idx in (0, 1):
                    d = root / f"{prefix}_{idx}"
                    (d / "format").mkdir(parents=True)
                    (d / "events").mkdir(parents=True)
                    (d / "type").write_text(str(20 + idx), encoding="utf-8")
                    (d / "cpumask").write_text("0,18\n", encoding="utf-8")
                    (d / "format" / "event").write_text("config:0-7\n", encoding="utf-8")
                    (d / "format" / "umask").write_text("config:8-15\n", encoding="utf-8")
                    (d / "events" / ev_name).write_text(ev_spec + "\n", encoding="utf-8")

                opened = []
                counters = {}
                closed = []

                def fake_open(pmu_type, config, cpu):
                    fd = len(opened) + 100
                    opened.append((pmu_type, config, cpu))
                    counters[fd] = 0
                    return fd

                q = _QpiReader(
                    pmu_root=str(root),
                    opener=fake_open,
                    reader=lambda fd: counters[fd],
                    closer=lambda fd: closed.append(fd),
                )
                self.assertTrue(q.ok())
                self.assertEqual(q.kind, kind)
                self.assertEqual(q.links, 2)
                self.assertTrue(all(cfg == expected_cfg for _, cfg, _ in opened))
                # First sample establishes baseline
                self.assertEqual(q.read(now=100.0), (None, None))
                # Advance counters over 2 seconds: 2 links * 1_048_576 flits on RX (cpu 18), half on TX (cpu 0)
                for fd, (_, _, cpu) in zip(range(100, 100 + len(opened)), opened):
                    counters[fd] = 1_048_576 if cpu == 18 else 524_288
                rx_mb, tx_mb = q.read(now=102.0)
                self.assertAlmostEqual(rx_mb, (2 * 1_048_576 * bpf) / 2.0 / 2**20, places=4)
                self.assertAlmostEqual(tx_mb, (2 * 524_288 * bpf) / 2.0 / 2**20, places=4)
                q.close()
                self.assertEqual(len(closed), 4)
                self.assertFalse(q.ok())

    def test_qpi_reader_r3qpi_fallback(self):
        import tempfile
        from serve.telemetry import _QpiReader

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "uncore_r3qpi_0"
            (d / "format").mkdir(parents=True)
            (d / "type").write_text("18\n", encoding="utf-8")
            (d / "cpumask").write_text("0,12\n", encoding="utf-8")
            (d / "format" / "event").write_text("config:0-7\n", encoding="utf-8")
            (d / "format" / "umask").write_text("config:8-15\n", encoding="utf-8")

            opened = []
            counters = {}

            def fake_open(pmu_type, config, cpu):
                fd = len(opened) + 200
                opened.append((pmu_type, config, cpu))
                counters[fd] = 0
                return fd

            q = _QpiReader(pmu_root=str(tmp), opener=fake_open, reader=lambda fd: counters[fd], closer=lambda _: None)
            self.assertTrue(q.ok())
            self.assertEqual(q.kind, "QPI")
            self.assertEqual(q.links, 1)
            self.assertTrue(all(cfg == 0x0424 for _, cfg, _ in opened))
            self.assertEqual(q.read(now=10.0), (None, None))
            # R3QPI is RX on each socket: cpu 0 = RX (S1->S0), cpu 12 = TX (S0->S1); 64 B/count
            for fd, (_, _, cpu) in zip(range(200, 200 + len(opened)), opened):
                counters[fd] = 1_048_576 if cpu == 0 else 524_288
            rx_mb, tx_mb = q.read(now=12.0)
            self.assertAlmostEqual(rx_mb, (1_048_576 * 64.0) / 2.0 / 2**20, places=4)
            self.assertAlmostEqual(tx_mb, (524_288 * 64.0) / 2.0 / 2**20, places=4)
            q.close()

    def test_qpi_reader_handles_permission_denied(self):
        import errno
        import tempfile
        from serve.telemetry import _QpiReader

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "uncore_qpi_0"
            d.mkdir()
            (d / "type").write_text("20\n", encoding="utf-8")
            (d / "cpumask").write_text("0,14\n", encoding="utf-8")

            def deny(*_):
                raise OSError(errno.EACCES, "Permission denied")

            q = _QpiReader(pmu_root=str(tmp), opener=deny)
            self.assertFalse(q.ok())
            self.assertEqual(q.kind, "QPI")
            self.assertEqual(q.links, 1)
            self.assertIn("perf_event_paranoid", q.note or "")

    def test_qpi_reader_closes_opened_fds_on_partial_open_failure(self):
        import errno
        import tempfile
        from serve.telemetry import _QpiReader

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "uncore_qpi_0"
            d.mkdir()
            (d / "type").write_text("20\n", encoding="utf-8")
            (d / "cpumask").write_text("0,14\n", encoding="utf-8")

            opened = []
            closed = []

            def fail_second(pmu_type, config, cpu):
                if opened:
                    raise OSError(errno.EMFILE, "Too many open files")
                fd = 200
                opened.append(fd)
                return fd

            q = _QpiReader(pmu_root=str(tmp), opener=fail_second, closer=lambda fd: closed.append(fd))
            self.assertFalse(q.ok())
            self.assertEqual(opened, [200])
            self.assertEqual(closed, [200])

    def test_qpi_reader_returns_none_on_counter_reset(self):
        import tempfile
        from serve.telemetry import _QpiReader

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "uncore_qpi_0"
            d.mkdir()
            (d / "type").write_text("20\n", encoding="utf-8")
            (d / "cpumask").write_text("0,14\n", encoding="utf-8")

            counters = {}
            seq = [100]

            def fake_open(pmu_type, config, cpu):
                fd = seq[0]
                seq[0] += 1
                counters[fd] = 1000
                return fd

            q = _QpiReader(pmu_root=str(tmp), opener=fake_open,
                           reader=lambda fd: counters[fd], closer=lambda fd: None)
            self.assertEqual(q.read(now=10.0), (None, None))
            for fd in counters:
                counters[fd] = 500
            self.assertEqual(q.read(now=11.0), (None, None))
            q.close()

    def test_prometheus_includes_numa_ram_and_qpi(self):
        from serve.prometheus import Latencies, render as prom_render

        metrics = {
            "time": 1000.0,
            "engine": {"model": "m", "max_context": 4096},
            "live": {"state": "idle", "queued": 0},
            "hardware": {
                "cpu": 15.0,
                "ram_used": 100 << 30, "ram_total": 256 << 30,
                "numa_ram": [
                    {"node": 0, "used": 60 << 30, "total": 128 << 30},
                    {"node": 1, "used": 40 << 30, "total": 128 << 30},
                ],
                "qpi_rx_mb": 512.0, "qpi_tx_mb": 256.0,
            },
            "hardware_static": {"sockets": 2, "numa_nodes": 2, "cores": 36, "threads": 72,
                                "qpi_kind": "QPI", "qpi_links": 2},
            "history": {"qpi_rx_mb": [100.0, 512.0], "qpi_tx_mb": [50.0, 256.0]},
            "requests": [],
        }
        prom = prom_render(metrics, Latencies().snapshot())
        self.assertIn('strata:numa_ram_used_bytes{model_name="m",node="0"}', prom)
        self.assertIn('strata:numa_ram_total_bytes{model_name="m",node="1"}', prom)
        self.assertIn('strata:hardware_qpi_rx_bytes_per_second{model_name="m"}', prom)
        self.assertIn('strata:hardware_qpi_tx_bytes_per_second{model_name="m"}', prom)

    def test_overview_includes_numa_ram_and_qpi(self):
        try:
            from rich.console import Console
            from strata_cli import overview
        except ImportError:
            self.skipTest("rich is not installed")

        metrics = {
            "time": 1000.0,
            "engine": {"model": "m", "max_context": 4096},
            "live": {"state": "idle", "queued": 0},
            "hardware": {
                "cpu": 15.0,
                "ram_used": 100 << 30, "ram_total": 256 << 30,
                "numa_ram": [
                    {"node": 0, "used": 60 << 30, "total": 128 << 30},
                    {"node": 1, "used": 40 << 30, "total": 128 << 30},
                ],
                "qpi_rx_mb": 512.0, "qpi_tx_mb": 256.0,
            },
            "hardware_static": {"sockets": 2, "numa_nodes": 2, "cores": 36, "threads": 72,
                                "qpi_kind": "QPI", "qpi_links": 2},
            "history": {"qpi_rx_mb": [100.0, 512.0], "qpi_tx_mb": [50.0, 256.0]},
            "requests": [],
        }
        model = overview.build(metrics)
        con = Console(width=110, height=40, record=True)
        con.print(overview.render(model, width=110, height=40, connection="http://localhost:8080", now=1000.0))
        text = con.export_text()
        self.assertIn("NUMA 0 RAM", text)
        self.assertIn("NUMA 1 RAM", text)
        self.assertIn("QPI", text)
        self.assertIn("rx 512", text)
        self.assertIn("tx 256", text)


if __name__ == "__main__":
    unittest.main()
