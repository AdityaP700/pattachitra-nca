#!/usr/bin/env python3
"""Train all core Pattachitra / Kalighat motifs, render GIFs, compute M5 metrics, and export web JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nca.train import build_parser, train

DEFAULT_MOTIFS = [
    "jagannath",
    "ganesha",
    "shiva_nandin",
    "narasimha",
    "hari_hara",
]


def main() -> None:
    p = argparse.ArgumentParser(description="Train all Pattachitra NCA motifs.")
    p.add_argument("--motifs", nargs="+", default=DEFAULT_MOTIFS)
    p.add_argument("--size", type=int, default=40)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--lr-decay-step", type=int, default=1500)
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    args = p.parse_args()

    train_parser = build_parser()
    results = []
    out_path = Path("experiments/m5_metrics.json")

    for motif in args.motifs:
        print(f"\n================ Training motif: {motif} ================", flush=True)
        t_args = train_parser.parse_args(
            [
                "--target", motif,
                "--name", motif,
                "--size", str(args.size),
                "--steps", str(args.steps),
                "--lr-decay-step", str(args.lr_decay_step),
                "--checkpoint-dir", args.checkpoint_dir,
                "--save-every", "1000",
                "--resume",
                "--render-gifs",
                "--no-tqdm",
            ]
        )
        res = train(t_args)
        results.append(res)
        # Write incremental progress after each motif
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\nAll {len(results)} motifs trained! Saved metrics to {out_path}", flush=True)


if __name__ == "__main__":
    main()
