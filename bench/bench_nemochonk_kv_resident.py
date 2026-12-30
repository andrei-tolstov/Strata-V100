#!/usr/bin/env python3
"""
Benchmark sweep for finding the fastest combination of --kv-resident, --vram-elastic,
--kv-init, and --kv (bf16 / q8_0 / q4_0) in strata-nemochonk.

Usage example:
  python3 bench/bench_nemochonk_kv_resident.py \
      --bin ./build/src/nemochonk/strata-nemochonk \
      --model /opt/models/nemochonk-nano \
      --max-context 131072 \
      --pp 4096,32768,65536 \
      --tg 128 \
      --kv-types bf16,q8_0 \
      --kv-residents 0,16384,32768,65536 \
      --elastics 0,1 \
      --kv-inits 4096,8192 \
      --extra-args "--cuda-graph 1 --prefill auto:4096"
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROW_RE = re.compile(
    r"^\|\s*(?P<mode>[^|]+?)\s*\|\s*(?P<gpus>\d+)\s*\|\s*(?P<pp_tok>\d+)\s*\|\s*(?P<tg_tok>\d+)\s*\|"
    r"\s*(?P<pp_tps>[0-9.]+)\s*\|\s*(?P<tg_tps>[0-9.]+)\s*\|\s*(?P<hit>[0-9.]+)%\s*\|\s*(?P<promos>\d+)\s*\|$"
)
ELASTIC_RE = re.compile(
    r"\[nc\]\s+elastic KV:.*?ctx=(?P<ctx>\d+)\s+kv_slots=(?P<slots>\d+)/(?P<cap>\d+)\s+"
    r"host_chunks=(?P<chunks>\d+)\s+\(borrowed\s+(?P<borrowed>\d+)\s+chunks,\s+live_experts=(?P<experts>\d+),\s+"
    r"free=(?P<free_mib>[0-9.]+)\s+MiB\)"
)
ELASTIC_PLAIN_RE = re.compile(
    r"\[nc\]\s+elastic KV:.*?mapped\s+(?P<ctx>\d+)\s+tok\s+\(borrowed\s+(?P<borrowed>\d+)\s+chunks,\s+"
    r"live_experts=(?P<experts>\d+),\s+free=(?P<free_mib>[0-9.]+)\s+MiB\)"
)
KV_STREAM_RE = re.compile(
    r"\[nc\]\s+KV streaming \(--kv-resident\):\s+(?P<res>\d+)/(?P<ctx>\d+)\s+slots/layer.*max\s+(?P<ram_gib>[0-9.]+)\s+GiB"
)
KV_STREAM_STATS_RE = re.compile(
    r"\[nc\]\s+KV stream:\s+lookups=(?P<lookups>\d+)\s+misses=(?P<misses>\d+)\s+\(hit=(?P<hit>[0-9.]+)%\)\s+overflows=(?P<overflows>\d+)"
)


@dataclasses.dataclass
class BenchConfig:
    kv: str
    kv_resident: int
    vram_elastic: int
    kv_init: int

    def label(self) -> str:
        el = f"elastic=1(init={self.kv_init})" if self.vram_elastic else "elastic=0"
        res = f"res={self.kv_resident}" if self.kv_resident > 0 else "res=all"
        return f"kv={self.kv} {res} {el}"

    def cli_args(self, max_context: int, pp_csv: str, tg: int, repeats: int) -> list[str]:
        args = [
            "--max-context", str(max_context),
            "--kv", self.kv,
            "--bench",
            "--pp", pp_csv,
            "--tg", str(tg),
            "--repeats", str(repeats),
        ]
        if self.kv_resident > 0:
            args += ["--kv-resident", str(self.kv_resident)]
        if self.vram_elastic:
            args += ["--vram-elastic", "1", "--kv-init", str(self.kv_init)]
        else:
            args += ["--vram-elastic", "0"]
        return args


def query_gpu_mem_used_mib(gpu_index: int = 0) -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu_index}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return None


def parse_bench_output(stdout: str, stderr: str) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for ln in stdout.splitlines():
        m = ROW_RE.match(ln.strip())
        if not m:
            continue
        rows.append({
            "mode": m.group("mode").strip(),
            "gpus": int(m.group("gpus")),
            "pp_tok": int(m.group("pp_tok")),
            "tg_tok": int(m.group("tg_tok")),
            "pp_tps": float(m.group("pp_tps")),
            "tg_tps": float(m.group("tg_tps")),
            "vram_hit_pct": float(m.group("hit")),
            "promotes": int(m.group("promos")),
        })

    elastic_events: list[dict[str, Any]] = []
    stream_info: dict[str, Any] = {}
    stream_stats: list[dict[str, Any]] = []
    for ln in stderr.splitlines():
        ms = KV_STREAM_RE.search(ln)
        if ms:
            stream_info = {
                "resident_slots": int(ms.group("res")),
                "max_ctx": int(ms.group("ctx")),
                "max_host_ram_gib": float(ms.group("ram_gib")),
            }
        mst = KV_STREAM_STATS_RE.search(ln)
        if mst:
            stream_stats.append({
                "lookups": int(mst.group("lookups")),
                "misses": int(mst.group("misses")),
                "hit_pct": float(mst.group("hit")),
                "overflows": int(mst.group("overflows")),
            })
        me = ELASTIC_RE.search(ln)
        if me:
            elastic_events.append({
                "ctx": int(me.group("ctx")),
                "kv_slots": int(me.group("slots")),
                "resident_cap": int(me.group("cap")),
                "host_chunks": int(me.group("chunks")),
                "borrowed_chunks": int(me.group("borrowed")),
                "live_experts": int(me.group("experts")),
                "free_mib": float(me.group("free_mib")),
            })
            continue
        mp = ELASTIC_PLAIN_RE.search(ln)
        if mp:
            elastic_events.append({
                "ctx": int(mp.group("ctx")),
                "borrowed_chunks": int(mp.group("borrowed")),
                "live_experts": int(mp.group("experts")),
                "free_mib": float(mp.group("free_mib")),
            })

    # Group by pp_tok (average across repeats)
    by_pp: dict[int, dict[str, float]] = {}
    grouped: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault(r["pp_tok"], []).append(r)
    for pp_tok, items in sorted(grouped.items()):
        by_pp[pp_tok] = {
            "pp_tps": sum(x["pp_tps"] for x in items) / len(items),
            "tg_tps": sum(x["tg_tps"] for x in items) / len(items),
            "vram_hit_pct": sum(x["vram_hit_pct"] for x in items) / len(items),
            "promotes": sum(x["promotes"] for x in items) / len(items),
        }

    return {
        "rows": rows,
        "by_pp": by_pp,
        "stream_info": stream_info,
        "stream_stats": stream_stats,
        "elastic_events": elastic_events,
    }


def build_configs(
    kv_types: list[str],
    kv_residents: list[int],
    elastics: list[int],
    kv_inits: list[int],
    max_context: int,
) -> list[BenchConfig]:
    configs: list[BenchConfig] = []
    seen: set[tuple[str, int, int, int]] = set()
    for kv, res, el in itertools.product(kv_types, kv_residents, elastics):
        if res >= max_context and res > 0:
            # Redundant with res=0 (all in VRAM)
            continue
        inits = kv_inits if el else [0]
        for ki in inits:
            if el and res > 0 and ki > res:
                # kv_init > kv_resident is clamped internally; avoid duplicate points
                continue
            key = (kv, res, el, ki)
            if key in seen:
                continue
            seen.add(key)
            configs.append(BenchConfig(kv=kv, kv_resident=res, vram_elastic=el, kv_init=ki))
    return configs


def run_one(
    binary: str,
    model: str,
    cfg: BenchConfig,
    max_context: int,
    pp_csv: str,
    tg: int,
    repeats: int,
    extra_args: list[str],
    timeout_s: int,
    gpu_index: int,
) -> dict[str, Any]:
    cmd = [binary, "--model", model] + cfg.cli_args(max_context, pp_csv, tg, repeats) + extra_args
    t0 = time.monotonic()
    vram_before = query_gpu_mem_used_mib(gpu_index)
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        elapsed = time.monotonic() - t0
        parsed = parse_bench_output(proc.stdout, proc.stderr)
        status = "ok" if (proc.returncode == 0 and parsed["rows"]) else (
            "no_rows" if proc.returncode == 0 else f"err({proc.returncode})"
        )
        err_tail = ""
        if status != "ok":
            err_lines = [l for l in (proc.stderr + "\n" + proc.stdout).splitlines() if l.strip()]
            err_tail = " | ".join(err_lines[-4:])
        return {
            "config": dataclasses.asdict(cfg),
            "label": cfg.label(),
            "cmd": " ".join(shlex.quote(x) for x in cmd),
            "status": status,
            "returncode": proc.returncode,
            "elapsed_s": round(elapsed, 2),
            "vram_before_mib": vram_before,
            "error": err_tail,
            **parsed,
        }
    except subprocess.TimeoutExpired:
        return {
            "config": dataclasses.asdict(cfg),
            "label": cfg.label(),
            "cmd": " ".join(shlex.quote(x) for x in cmd),
            "status": "timeout",
            "returncode": -1,
            "elapsed_s": float(timeout_s),
            "rows": [],
            "by_pp": {},
            "stream_info": {},
            "stream_stats": [],
            "elastic_events": [],
            "error": f"Timed out after {timeout_s}s",
        }


def print_summary(results: list[dict[str, Any]], pp_list: list[int], target_pp: int) -> None:
    print("\n=== Benchmark Summary ===")
    hdr_cols = ["Config", "Status"]
    for p in pp_list:
        hdr_cols.append(f"pp@{p}")
        hdr_cols.append(f"tg@{p}")
    hdr_cols += ["VRAM Hit%", "Borrows", "Time(s)"]
    print("| " + " | ".join(hdr_cols) + " |")
    print("|" + "|".join(["---"] * len(hdr_cols)) + "|")

    def sort_key(r: dict[str, Any]) -> tuple[int, float, float]:
        if r["status"] != "ok":
            return (1, 0.0, 0.0)
        by_pp = r["by_pp"]
        m = by_pp.get(target_pp) or (by_pp[max(by_pp)] if by_pp else None)
        if not m:
            return (1, 0.0, 0.0)
        return (0, -m["tg_tps"], -m["pp_tps"])

    ranked = sorted(results, key=sort_key)
    for r in ranked:
        by_pp = r["by_pp"]
        cols = [r["label"], r["status"]]
        hit_vals = []
        for p in pp_list:
            m = by_pp.get(p)
            if m:
                cols.append(f"{m['pp_tps']:.1f}")
                cols.append(f"{m['tg_tps']:.2f}")
                hit_vals.append(m["vram_hit_pct"])
            else:
                cols.append("-")
                cols.append("-")
        avg_hit = f"{sum(hit_vals) / len(hit_vals):.1f}%" if hit_vals else "-"
        borrows = sum(e.get("borrowed_chunks", 0) for e in r.get("elastic_events", []))
        cols += [avg_hit, str(borrows), f"{r['elapsed_s']:.1f}"]
        print("| " + " | ".join(cols) + " |")

    ok_runs = [r for r in ranked if r["status"] == "ok" and r["by_pp"]]
    if not ok_runs:
        print("\nNo successful benchmark runs.")
        return

    best_tg = max(ok_runs, key=lambda r: (r["by_pp"].get(target_pp) or r["by_pp"][max(r["by_pp"])])["tg_tps"])
    best_pp = max(ok_runs, key=lambda r: (r["by_pp"].get(target_pp) or r["by_pp"][max(r["by_pp"])])["pp_tps"])

    mt = best_tg["by_pp"].get(target_pp) or best_tg["by_pp"][max(best_tg["by_pp"])]
    mp = best_pp["by_pp"].get(target_pp) or best_pp["by_pp"][max(best_pp["by_pp"])]
    print(f"\nBest decode (tg@{target_pp}): {best_tg['label']} -> tg={mt['tg_tps']:.2f} tok/s, pp={mt['pp_tps']:.1f} tok/s")
    print(f"  Command: {best_tg['cmd']}")
    print(f"Best prefill (pp@{target_pp}): {best_pp['label']} -> pp={mp['pp_tps']:.1f} tok/s, tg={mp['tg_tps']:.2f} tok/s")
    print(f"  Command: {best_pp['cmd']}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Speed sweep for strata-nemochonk --kv-resident + --vram-elastic")
    ap.add_argument("--bin", required=True, help="Path to strata-nemochonk executable")
    ap.add_argument("--model", required=True, help="Path to NemoChonk GGUF file or Safetensors dir")
    ap.add_argument("--max-context", type=int, default=65536, help="Max KV context length (default: 65536)")
    ap.add_argument("--pp", default="4096,16384,32768", help="Comma-separated prefill lengths (default: 4096,16384,32768)")
    ap.add_argument("--tg", type=int, default=64, help="Decode tokens per prompt length (default: 64)")
    ap.add_argument("--repeats", type=int, default=1, help="Repeats per prompt length (default: 1)")
    ap.add_argument("--kv-types", default="bf16,q8_0", help="Comma-separated --kv formats (default: bf16,q8_0)")
    ap.add_argument("--kv-residents", default="0,8192,16384,32768", help="Comma-separated --kv-resident values (0 = all VRAM)")
    ap.add_argument("--elastics", default="0,1", help="Comma-separated --vram-elastic values (default: 0,1)")
    ap.add_argument("--kv-inits", default="4096,8192", help="Comma-separated --kv-init values when elastic=1 (default: 4096,8192)")
    ap.add_argument("--extra-args", default="", help="Extra flags passed verbatim to strata-nemochonk")
    ap.add_argument("--timeout", type=int, default=600, help="Per-run timeout in seconds (default: 600)")
    ap.add_argument("--gpu", type=int, default=0, help="GPU index for nvidia-smi telemetry (default: 0)")
    ap.add_argument("--out", default="bench/results/nemochonk_kv_resident_sweep.json", help="Output JSON report path")
    ap.add_argument("--dry-run", action="store_true", help="Print planned commands without executing")
    args = ap.parse_args()

    pp_list = [int(x.strip()) for x in args.pp.split(",") if x.strip()]
    if not pp_list:
        print("Error: --pp must specify at least one prompt length", file=sys.stderr)
        return 2
    kv_types = [x.strip() for x in args.kv_types.split(",") if x.strip()]
    kv_residents = [int(x.strip()) for x in args.kv_residents.split(",") if x.strip()]
    elastics = [int(x.strip()) for x in args.elastics.split(",") if x.strip()]
    kv_inits = [int(x.strip()) for x in args.kv_inits.split(",") if x.strip()]
    extra_args = shlex.split(args.extra_args) if args.extra_args.strip() else []

    configs = build_configs(kv_types, kv_residents, elastics, kv_inits, args.max_context)
    print(f"Planned {len(configs)} configurations (max_context={args.max_context}, pp={pp_list}, tg={args.tg}):")
    for idx, c in enumerate(configs, 1):
        print(f"  [{idx}/{len(configs)}] {c.label()}")

    if args.dry_run:
        return 0

    results: list[dict[str, Any]] = []
    for idx, c in enumerate(configs, 1):
        print(f"\n>>> [{idx}/{len(configs)}] Running {c.label()} ...", flush=True)
        res = run_one(
            args.bin, args.model, c, args.max_context, args.pp, args.tg, args.repeats,
            extra_args, args.timeout, args.gpu,
        )
        if res["status"] == "ok":
            parts = [f"pp@{p}={m['pp_tps']:.1f} tg@{p}={m['tg_tps']:.2f}" for p, m in sorted(res["by_pp"].items())]
            print(f"    OK ({res['elapsed_s']:.1f}s): " + " | ".join(parts), flush=True)
        else:
            print(f"    {res['status']} ({res['elapsed_s']:.1f}s): {res['error']}", flush=True)
        results.append(res)

    target_pp = max(pp_list)
    print_summary(results, pp_list, target_pp)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "binary": args.bin,
        "model": args.model,
        "max_context": args.max_context,
        "pp": pp_list,
        "tg": args.tg,
        "repeats": args.repeats,
        "extra_args": extra_args,
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON results to: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
