#!/usr/bin/env python3
"""D4 Export: Export all 5 trained Doomsday Mode stages to web/models/ using nca.export.

Also embeds the downscaled target RGBA reference in `doomsday_manifest.json` so
`web/doomsday.html` can compute exact live pixel recovery % during the HEAL phase.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from nca.export import export_checkpoint_to_dict

STAGE_TITLES = {
    1: "Stage 1 — Vulnerable (Holes ~10%)",
    2: "Stage 2 — Scarred (Holes + Slash ~20%)",
    3: "Stage 3 — Split-Proof (+ Half-Cut ~35%)",
    4: "Stage 4 — Blast-Hardened (+ Bomb ~50%)",
    5: "Stage 5 — UNKILLABLE (All + Scramble 50-70%)",
}


def main() -> None:
    p = argparse.ArgumentParser(description="Export Doomsday Mode stages to web/models/.")
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/doomsday"))
    p.add_argument("--target", type=Path, default=Path("data/targets/doomsday_64.png"))
    p.add_argument("--out-dir", type=Path, default=Path("web/models"))
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stages_meta = []

    for stage in range(1, 6):
        ckpt = args.checkpoint_dir / f"doomsday_stage{stage}_final.pt"
        if not ckpt.exists():
            print(f"[warn] Missing {ckpt}, skipping Stage {stage}")
            continue
        data = export_checkpoint_to_dict(ckpt)
        data["name"] = f"doomsday_stage{stage}"
        data["stage"] = stage
        data["title"] = STAGE_TITLES[stage]
        out_file = args.out_dir / f"doomsday_stage{stage}.json"
        out_file.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        print(f"Exported Stage {stage} -> {out_file} ({out_file.stat().st_size / 1024:.1f} KB)")
        stages_meta.append(
            {
                "stage": stage,
                "name": data["name"],
                "title": STAGE_TITLES[stage],
                "file": f"models/{out_file.name}",
                "grid_size": data["grid_size"],
                "steps_trained": data["steps_trained"],
            }
        )

    # Save compact target RGBA [H*W*4 uint8] for exact live recovery % in browser
    target_info = {}
    if args.target.exists():
        im = Image.open(args.target).convert("RGBA")
        arr = np.asarray(im, dtype=np.uint8)
        target_file = args.out_dir / "doomsday_target.json"
        target_file.write_text(
            json.dumps({"width": im.width, "height": im.height, "rgba": arr.reshape(-1).tolist()}, separators=(",", ":")),
            encoding="utf-8",
        )
        target_info = {"file": "models/doomsday_target.json", "width": im.width, "height": im.height}
        print(f"Exported target reference -> {target_file} ({target_file.stat().st_size / 1024:.1f} KB)")

    manifest_path = args.out_dir / "doomsday_manifest.json"
    manifest_path.write_text(
        json.dumps({"target": target_info, "stages": stages_meta}, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {manifest_path} ({len(stages_meta)} stages)")


if __name__ == "__main__":
    main()
