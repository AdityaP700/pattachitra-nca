#!/usr/bin/env python3
"""D0 Prep: Prepare user-owned `data/doomsday.png` for Doomsday Mode NCA training.

- Loads `data/doomsday.png` (never downloads or scrapes external character art).
- Removes background via `rembg` (u2netp, fast 4.7 MB model) unless already transparent.
- Crops tightly to subject, pads square with transparent breathing room, resizes to
  64 px and 48 px RGBA with premultiplied alpha.
- Saves prepared targets in `data/targets/doomsday_64.png`, `data/targets/doomsday_48.png`
  and a visual contact sheet in `docs/doomsday/contact_sheet.png`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data.prepare import crop_pad_resize, premultiply_alpha, remove_background


def has_meaningful_alpha(img: Image.Image) -> bool:
    """Return True if the input image already has a transparent background."""
    if img.mode != "RGBA":
        return False
    alpha = np.asarray(img)[..., 3]
    transparent_frac = float((alpha < 20).mean())
    opaque_frac = float((alpha > 200).mean())
    return transparent_frac >= 0.10 and opaque_frac >= 0.05


def save_doomsday_contact_sheet(
    orig: Image.Image,
    cutout: Image.Image,
    img64: Image.Image,
    img48: Image.Image,
    out_path: Path,
) -> None:
    """Save a 4-panel contact sheet (Original | Cutout | 64px NCA | 48px Fast Test)."""
    cell = 220
    pad = 16
    label_h = 30
    w = 4 * cell + 5 * pad
    h = cell + label_h + 2 * pad
    sheet = Image.new("RGBA", (w, h), (20, 18, 22, 255))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    def unpremultiply(im: Image.Image) -> Image.Image:
        arr = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0
        a = arr[..., 3:4]
        rgb = np.where(a > 1e-4, np.clip(arr[..., :3] / np.maximum(a, 1e-4), 0.0, 1.0), 0.0)
        return Image.fromarray(
            np.clip(np.round(np.concatenate([rgb, a], axis=-1) * 255.0), 0, 255).astype(np.uint8),
            "RGBA",
        )

    panels = [
        ("Original (data/doomsday.png)", orig.convert("RGBA"), Image.Resampling.LANCZOS),
        ("Background Removed", cutout.convert("RGBA"), Image.Resampling.LANCZOS),
        ("64x64 RGBA (Main)", unpremultiply(img64), Image.Resampling.NEAREST),
        ("48x48 RGBA (Fast Test)", unpremultiply(img48), Image.Resampling.NEAREST),
    ]

    for i, (title, im, resample) in enumerate(panels):
        x0 = pad + i * (cell + pad)
        y0 = pad
        # Checkerboard
        tile = 11
        for ty in range(0, cell, tile):
            for tx in range(0, cell, tile):
                col = (44, 40, 48, 255) if ((tx // tile + ty // tile) % 2 == 0) else (32, 30, 36, 255)
                draw.rectangle(
                    [x0 + tx, y0 + ty, x0 + min(tx + tile, cell), y0 + min(ty + tile, cell)],
                    fill=col,
                )
        im_fit = im.copy()
        im_fit.thumbnail((cell, cell), resample)
        if resample == Image.Resampling.NEAREST:
            im_fit = im.resize((cell, cell), Image.Resampling.NEAREST)
        sheet.alpha_composite(im_fit, (x0 + (cell - im_fit.width) // 2, y0 + (cell - im_fit.height) // 2))
        draw.rectangle([x0, y0, x0 + cell, y0 + cell], outline=(110, 75, 85, 255), width=1)
        draw.text((x0 + 4, y0 + cell + 8), title, fill=(242, 232, 224, 255), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(out_path)
    print(f"Saved Doomsday contact sheet -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare data/doomsday.png for Doomsday Mode NCA.")
    parser.add_argument("--input", type=Path, default=Path("data/doomsday.png"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/targets"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs/doomsday"))
    parser.add_argument("--pad-fraction", type=float, default=0.14)
    parser.add_argument("--force-rembg", action="store_true", help="Run rembg even if input already has alpha")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Missing {args.input}. Place your own character art at data/doomsday.png "
            "(per Publishing Rule #1, this script never downloads or scrapes external art)."
        )

    orig = Image.open(args.input)
    if not args.force_rembg and has_meaningful_alpha(orig):
        print(f"Detected existing alpha channel in {args.input}; keeping transparency.")
        cutout = orig.convert("RGBA")
    else:
        print(f"Removing background from {args.input} with rembg (u2netp)...")
        cutout = remove_background(orig, mode="rembg")

    outputs = crop_pad_resize(cutout, sizes=[48, 64], pad_fraction=args.pad_fraction)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    p64 = args.out_dir / "doomsday_64.png"
    p48 = args.out_dir / "doomsday_48.png"
    outputs[64].save(p64)
    outputs[48].save(p48)
    print(f"Saved {p64} and {p48} (premultiplied RGBA)")

    save_doomsday_contact_sheet(
        orig=orig,
        cutout=cutout,
        img64=outputs[64],
        img48=outputs[48],
        out_path=args.docs_dir / "contact_sheet.png",
    )


if __name__ == "__main__":
    main()
