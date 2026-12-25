#!/usr/bin/env python3
"""M4 Optimisation Benchmark: measure each change on the same target and log steps/s & loss."""

from __future__ import annotations

import json
from pathlib import Path

from nca.train import build_parser, train


CONFIGS = [
    ("baseline_c16_h128_b8_fp32", []),
    ("bf16", ["--bf16"]),
    ("channels_last", ["--channels-last"]),
    ("batch16", ["--batch-size", "16"]),
    ("c12_h96", ["--channel-n", "12", "--hidden-n", "96"]),
    ("isotropic", ["--isotropic"]),
    ("compile", ["--compile"]),
]


def main() -> None:
    parser = build_parser()
    results = []
    for label, extra_args in CONFIGS:
        print(f"\n=== Benchmarking: {label} ===", flush=True)
        argv = [
            "--target", "jagannath",
            "--name", f"bench_{label}",
            "--size", "40",
            "--steps", "250",
            "--lr-decay-step", "200",
            "--save-every", "0",
            "--no-tqdm",
            *extra_args,
        ]
        args = parser.parse_args(argv)
        try:
            res = train(args)
            res["bench_label"] = label
            res["status"] = "ok"
            results.append(res)
        except Exception as exc:
            print(f"  [FAILED] {label}: {exc}", flush=True)
            results.append({"bench_label": label, "status": f"failed: {type(exc).__name__}: {exc}"})

    out = Path("experiments/m4_benchmark.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to {out}", flush=True)


if __name__ == "__main__":
    main()
