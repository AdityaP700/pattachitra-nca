#!/usr/bin/env python3
"""Export trained Growing NCA checkpoints to compact JSON weights for the WebGL/JS browser demo.

Each 16-channel, 128-hidden NCA has only ~8,320 float parameters (~33 KB raw, ~18 KB float16/rounded JSON),
so all motifs load instantaneously in the browser with zero backend required.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nca.model import GrowingNCA


def export_checkpoint_to_dict(ckpt_path: Path, decimals: int = 5) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model"]
    cfg = ckpt.get("config", {})

    fc0_w = state["fc0.weight"].squeeze(-1).squeeze(-1).numpy()  # [hidden_n, 3*channel_n]
    fc0_b = state["fc0.bias"].numpy()  # [hidden_n]
    fc1_w = state["fc1.weight"].squeeze(-1).squeeze(-1).numpy()  # [channel_n, hidden_n]

    hidden_n, perception_n = fc0_w.shape
    channel_n = fc1_w.shape[0]
    isotropic = bool(cfg.get("isotropic", False))
    fire_rate = float(cfg.get("fire_rate", 0.5))
    size = int(cfg.get("size", 56))

    return {
        "channel_n": channel_n,
        "hidden_n": hidden_n,
        "perception_n": perception_n,
        "fire_rate": fire_rate,
        "isotropic": isotropic,
        "grid_size": size,
        "seed_pos": cfg.get("seed_pos", [size // 2, size // 2]),
        "steps_trained": int(ckpt.get("step", 0)),
        "fc0_weight": np.round(fc0_w, decimals).tolist(),
        "fc0_bias": np.round(fc0_b, decimals).tolist(),
        "fc1_weight": np.round(fc1_w, decimals).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export NCA checkpoints to browser JSON weights.")
    parser.add_argument("--checkpoints", nargs="+", required=True, help="List of .pt checkpoint files")
    parser.add_argument("--out-dir", type=Path, default=Path("web/models"))
    parser.add_argument("--sources-csv", type=Path, default=Path("data/SOURCES.csv"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load Met provenance metadata keyed by target_name
    meta_by_target: dict[str, dict[str, str]] = {}
    if args.sources_csv.exists():
        with args.sources_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                tname = (row.get("target_name") or "").strip()
                if tname:
                    meta_by_target[tname] = {
                        "object_id": row["object_id"],
                        "title": row["title"],
                        "date": row["date"],
                        "culture": row["culture"],
                        "object_url": row["object_url"],
                        "license": row["license"],
                    }

    manifest: list[dict[str, Any]] = []
    for ckpt_str in args.checkpoints:
        ckpt_path = Path(ckpt_str)
        name = ckpt_path.stem.replace("_final", "").replace("_latest", "")
        data = export_checkpoint_to_dict(ckpt_path)
        data["name"] = name
        if name in meta_by_target:
            data["source"] = meta_by_target[name]

        out_file = args.out_dir / f"{name}.json"
        out_file.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        kb = out_file.stat().st_size / 1024.0
        print(f"Exported {name} -> {out_file} ({kb:.1f} KB)")
        manifest.append(
            {
                "name": name,
                "label": name.replace("_", " ").title(),
                "file": f"models/{name}.json",
                "grid_size": data["grid_size"],
                "channel_n": data["channel_n"],
                "hidden_n": data["hidden_n"],
                "source": data.get("source", {}),
            }
        )

    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {manifest_path} ({len(manifest)} models)")


if __name__ == "__main__":
    main()
