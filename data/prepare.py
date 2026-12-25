#!/usr/bin/env python3
"""Prepare Pattachitra / Odisha / Kalighat CC0 motifs for NCA training.

For each selected Met artwork:
1. Optional crop to isolate a clear motif (face, fish, bird, lotus, deity figure).
2. Background removal via `rembg` (with graceful threshold fallback if matte is empty).
3. Tight alpha-bounding-box crop + square transparent padding (~12% margin).
4. High-quality Lanczos resize to 40, 56, and 72 px RGBA with premultiplied alpha.
5. Saves `media/targets.png` contact sheet and updates `target_name` in `data/SOURCES.csv`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from rembg import new_session as rembg_new_session
    from rembg import remove as rembg_remove
except ImportError:
    rembg_remove = None
    rembg_new_session = None

_REMBG_SESSION = None


def _get_rembg_session():
    global _REMBG_SESSION
    if _REMBG_SESSION is None and rembg_new_session is not None:
        # u2netp is ~4.7 MB (vs 977 MB default bria-rmbg) and fast for 40-72px target cutouts
        _REMBG_SESSION = rembg_new_session("u2netp")
    return _REMBG_SESSION


def premultiply_alpha(img: Image.Image) -> Image.Image:
    """Convert an RGBA PIL image to premultiplied alpha RGBA."""
    arr = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
    alpha = arr[..., 3:4]
    arr[..., :3] = arr[..., :3] * alpha
    out = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def remove_background(img: Image.Image, mode: str = "rembg") -> Image.Image:
    """Remove background to produce clean RGBA cutout."""
    rgb = img.convert("RGB")
    if mode == "rembg" and rembg_remove is not None:
        # Downscale huge 4000px museum scans to <=1024px before segmentation for speed
        rgb_work = rgb.copy()
        rgb_work.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        cutout = rembg_remove(rgb_work, session=_get_rembg_session()).convert("RGBA")
        alpha = np.asarray(cutout)[..., 3]
        fg_ratio = float((alpha > 25).mean())
        if 0.05 <= fg_ratio <= 0.96:
            return cutout
        print(f"  [warn] rembg fg_ratio={fg_ratio:.3f} out of [0.05, 0.96], falling back to border-color matting")

    # Fallback: soft elliptical / border-color matte for full-bleed paintings
    arr = np.asarray(rgb, dtype=np.float32)
    h, w, _ = arr.shape
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
    bg_color = np.median(border, axis=0)
    dist = np.linalg.norm(arr - bg_color[None, None, :], axis=-1)
    # Soft threshold based on color distance from border median
    thresh = max(18.0, float(np.percentile(dist, 22)))
    alpha_f = np.clip((dist - thresh * 0.6) / (thresh * 0.8 + 1e-5), 0.0, 1.0)
    # Also apply gentle edge vignette so border artifacts vanish
    yy, xx = np.mgrid[0:h, 0:w]
    ry = (yy - (h - 1) / 2.0) / (h / 2.0)
    rx = (xx - (w - 1) / 2.0) / (w / 2.0)
    r = np.sqrt(rx**2 + ry**2)
    vignette = np.clip((1.05 - r) / 0.15, 0.0, 1.0)
    alpha_u8 = np.clip(np.round(alpha_f * vignette * 255.0), 0, 255).astype(np.uint8)
    rgba = np.dstack([np.asarray(rgb, dtype=np.uint8), alpha_u8])
    return Image.fromarray(rgba, mode="RGBA")


def crop_pad_resize(
    rgba: Image.Image,
    sizes: list[int],
    pad_fraction: float = 0.12,
    alpha_thresh: int = 20,
) -> dict[int, Image.Image]:
    """Tightly crop to non-transparent bbox, pad to square with margin, resize & premultiply."""
    arr = np.asarray(rgba.convert("RGBA"))
    mask = arr[..., 3] > alpha_thresh
    if mask.any():
        ys, xs = np.where(mask)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        rgba = rgba.crop((x0, y0, x1, y1))

    w, h = rgba.size
    side = int(round(max(w, h) * (1.0 + 2.0 * pad_fraction)))
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(rgba, ((side - w) // 2, (side - h) // 2))

    outputs: dict[int, Image.Image] = {}
    for s in sizes:
        resized = canvas.resize((s, s), Image.Resampling.LANCZOS)
        outputs[s] = premultiply_alpha(resized)
    return outputs


def make_contact_sheet(
    items: list[tuple[str, int, Image.Image]],
    out_path: Path,
    cell_size: int = 160,
) -> None:
    """Create a dark-checkerboard contact sheet of all prepared targets."""
    if not items:
        return
    cols = min(4, len(items))
    rows = (len(items) + cols - 1) // cols
    label_h = 34
    pad = 12
    sheet_w = cols * (cell_size + pad) + pad
    sheet_h = rows * (cell_size + label_h + pad) + pad
    sheet = Image.new("RGBA", (sheet_w, sheet_h), (22, 22, 28, 255))
    draw = ImageDraw.Draw(sheet)

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for idx, (name, oid, img) in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = pad + c * (cell_size + pad)
        y0 = pad + r * (cell_size + label_h + pad)

        # Draw subtle checkerboard behind transparent target
        tile = 10
        for ty in range(0, cell_size, tile):
            for tx in range(0, cell_size, tile):
                col = (44, 44, 54, 255) if ((tx // tile + ty // tile) % 2 == 0) else (34, 34, 42, 255)
                draw.rectangle([x0 + tx, y0 + ty, x0 + min(tx + tile, cell_size), y0 + min(ty + tile, cell_size)], fill=col)

        # Un-premultiply for crisp display over checkerboard
        arr = np.asarray(img, dtype=np.float32) / 255.0
        a = arr[..., 3:4]
        rgb = np.where(a > 1e-4, np.clip(arr[..., :3] / np.maximum(a, 1e-4), 0.0, 1.0), 0.0)
        disp = Image.fromarray(np.clip(np.round(np.concatenate([rgb, a], axis=-1) * 255.0), 0, 255).astype(np.uint8), "RGBA")
        disp = disp.resize((cell_size, cell_size), Image.Resampling.NEAREST)
        sheet.alpha_composite(disp, (x0, y0))

        draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], outline=(90, 90, 110, 255), width=1)
        draw.text((x0 + 4, y0 + cell_size + 4), f"{name}", fill=(240, 235, 220, 255), font=font)
        draw.text((x0 + 4, y0 + cell_size + 18), f"Met #{oid} (CC0)", fill=(160, 165, 180, 255), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(out_path)
    print(f"Saved contact sheet: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare RGBA premultiplied NCA targets from fetched Met images.")
    parser.add_argument("--sources-csv", type=Path, default=Path("data/SOURCES.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("data/motif_manifest.json"), help="JSON list of selected motifs")
    parser.add_argument("--targets-dir", type=Path, default=Path("data/targets"))
    parser.add_argument("--contact-sheet", type=Path, default=Path("media/targets.png"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[40, 56, 72])
    parser.add_argument("--primary-size", type=int, default=56)
    args = parser.parse_args()

    if not args.sources_csv.exists():
        raise FileNotFoundError(f"Run data/fetch_met.py first; missing {args.sources_csv}")

    with args.sources_csv.open("r", encoding="utf-8") as f:
        source_rows = list(csv.DictReader(f))
    by_id = {int(r["object_id"]): r for r in source_rows}

    if not args.manifest.exists():
        raise FileNotFoundError(
            f"Missing {args.manifest}. Create it with entries: "
            '[{"object_id": ..., "name": "...", "crop": [x0,y0,x1,y1] (optional normalized), "bg_mode": "rembg"}]'
        )

    manifest: list[dict[str, Any]] = json.loads(args.manifest.read_text(encoding="utf-8"))
    args.targets_dir.mkdir(parents=True, exist_ok=True)

    contact_items: list[tuple[str, int, Image.Image]] = []
    selected_map: dict[int, str] = {}

    for entry in manifest:
        oid = int(entry["object_id"])
        name = str(entry["name"]).strip()
        if oid not in by_id:
            print(f"[warn] Object {oid} ({name}) not found in {args.sources_csv}, skipping.")
            continue
        row = by_id[oid]
        if str(row.get("is_public_domain", "")).lower() != "true":
            raise ValueError(f"Refusing non-public-domain object {oid}")

        raw_path = Path(row["local_file"])
        if not raw_path.exists():
            print(f"[warn] Missing raw file {raw_path}, skipping.")
            continue

        print(f"Preparing motif '{name}' from Met #{oid} ({row['title'][:55]})...")
        img = Image.open(raw_path).convert("RGB")

        # Optional normalized crop [x0, y0, x1, y1] in [0, 1]
        crop = entry.get("crop")
        if crop and len(crop) == 4:
            w, h = img.size
            x0, y0, x1, y1 = crop
            img = img.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))

        bg_mode = entry.get("bg_mode", "rembg")
        rgba = remove_background(img, mode=bg_mode)
        pad_frac = float(entry.get("pad_fraction", 0.12))
        resized_map = crop_pad_resize(rgba, sizes=args.sizes, pad_fraction=pad_frac)

        for s, out_img in resized_map.items():
            out_path = args.targets_dir / f"{name}_{s}.png"
            out_img.save(out_path)
        # Also save primary size as `<name>.png` for convenience
        primary_img = resized_map[args.primary_size]
        primary_img.save(args.targets_dir / f"{name}.png")

        contact_items.append((name, oid, resized_map[max(args.sizes)]))
        selected_map[oid] = name

    # Update SOURCES.csv with target_name
    for row in source_rows:
        oid = int(row["object_id"])
        if oid in selected_map:
            row["target_name"] = selected_map[oid]

    fieldnames = list(source_rows[0].keys()) if source_rows else []
    with args.sources_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(source_rows)

    make_contact_sheet(contact_items, args.contact_sheet)
    print(f"Prepared {len(contact_items)} motifs in {args.targets_dir}.")


if __name__ == "__main__":
    main()
