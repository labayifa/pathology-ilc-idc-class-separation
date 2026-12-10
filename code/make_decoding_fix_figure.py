"""Generates the before/after comparison figure for the CPTAC-BRCA DICOM
decoding fix (Appendix G.1 / final_update/02_appendix_g1_dicom_decoder_rewrite.md):
one panel decoded with pydicom's default path (raw=False, the original bug
-- a redundant YBR-to-RGB conversion on already-RGB JPEG 2000 output) and
one with raw=True (the fix). Renders the thumbnail-layer DICOM instance for
a chosen patient (default 05BR031, the patient used for the original
by-eye verification in notes/verification_log.md Section 5) both ways, side
by side, plus a quantitative check of one background-region pixel against
the documented bug signature ((255, 121, 255) instead of near-white).

This re-implements dicom_tiled_slide.py's series-loading and tiled-frame
reassembly logic with `raw` as an explicit parameter, since the real
DicomTiledSlide class now hardcodes raw=True (the fix) and no longer
exposes the buggy path at all -- this script needs both, only to produce
the comparison figure.

Usage:
    python make_decoding_fix_figure.py --slide-dir "/Volumes/Carmel Disk/Cancer_Data_Carmel/Pathology_Project/cptac_slides" [--patient 05BR031]
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pydicom
from PIL import Image, ImageDraw, ImageFont
from pydicom.pixels import pixel_array

OUT_DIR = Path("/private/tmp/claude-501/s/290951570476/scratchpad/decoding_fix_figure")


def load_thumb_instance(series_dir: Path):
    volume_instances = []
    for f in sorted(series_dir.glob("*.dcm")):
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
        except Exception:
            continue
        image_type = list(getattr(ds, "ImageType", []))
        if len(image_type) >= 3 and image_type[2] == "VOLUME":
            volume_instances.append((f, ds))
    if not volume_instances:
        raise ValueError(f"no VOLUME-type DICOM instances found in {series_dir}")
    volume_instances.sort(key=lambda t: int(t[1].TotalPixelMatrixRows))
    thumb_path, _ = volume_instances[0]
    return pydicom.dcmread(thumb_path)


def render_thumbnail(ds, raw: bool) -> Image.Image:
    total_w = int(ds.TotalPixelMatrixColumns)
    total_h = int(ds.TotalPixelMatrixRows)
    cols, rows = int(ds.Columns), int(ds.Rows)
    n_cols = math.ceil(total_w / cols)
    n_rows = math.ceil(total_h / rows)

    canvas = np.zeros((n_rows * rows, n_cols * cols, 3), dtype=np.uint8)
    n_frames = n_rows * n_cols
    for idx in range(n_frames):
        frame = pixel_array(ds, index=idx, decoding_plugin="pylibjpeg", raw=raw)
        if frame.ndim == 2:
            frame = np.stack([frame] * 3, axis=-1)
        r, c = divmod(idx, n_cols)
        canvas[r * rows:(r + 1) * rows, c * cols:(c + 1) * cols] = frame

    return Image.fromarray(canvas[:total_h, :total_w])


def background_pixel_check(img: Image.Image) -> tuple[int, int, int]:
    arr = np.asarray(img)
    h, w = arr.shape[:2]
    # Sample a small patch near a corner, which is background on typical
    # WSI thumbnails (tissue is usually centered); median is robust to a
    # few stray tissue/artifact pixels at the very corner.
    patch = arr[: h // 20, : w // 20].reshape(-1, 3)
    return tuple(int(x) for x in np.median(patch, axis=0))


def label_panel(img: Image.Image, text: str) -> Image.Image:
    img = img.copy()
    draw = ImageDraw.Draw(img)
    bar_h = 36
    draw.rectangle([0, 0, img.width, bar_h], fill=(0, 0, 0))
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
    except Exception:
        font = ImageFont.load_default()
    draw.text((8, 6), text, fill=(255, 255, 255), font=font)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slide-dir", type=Path, required=True)
    parser.add_argument("--patient", default="05BR031")
    parser.add_argument(
        "--series-dir",
        type=Path,
        default=None,
        help="Override: exact series directory, if --slide-dir/--patient lookup doesn't apply",
    )
    args = parser.parse_args()

    if args.series_dir is not None:
        series_dir = args.series_dir
    else:
        candidates = sorted((args.slide_dir / "cptac_brca" / args.patient).glob("*/SM_*"))
        if not candidates:
            raise SystemExit(
                f"No series directory found under {args.slide_dir / 'cptac_brca' / args.patient} "
                "-- pass --series-dir explicitly if the layout differs."
            )
        series_dir = candidates[0]

    print(f"Reading thumbnail-layer instance from: {series_dir}")
    ds = load_thumb_instance(series_dir)

    print("Decoding with raw=False (the original bug)...")
    buggy = render_thumbnail(ds, raw=False)
    print("Decoding with raw=True (the fix)...")
    fixed = render_thumbnail(ds, raw=True)

    buggy_bg = background_pixel_check(buggy)
    fixed_bg = background_pixel_check(fixed)
    print(f"Background-region median RGB -- raw=False: {buggy_bg}  raw=True: {fixed_bg}")
    print("Documented bug signature: a white background decodes to ~(255, 121, 255) under raw=False.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    buggy.save(OUT_DIR / f"{args.patient}_raw_false_buggy.png")
    fixed.save(OUT_DIR / f"{args.patient}_raw_true_fixed.png")

    target_h = 700
    def resized(img):
        w = int(img.width * target_h / img.height)
        return img.resize((w, target_h), Image.LANCZOS)

    panel_a = label_panel(resized(buggy), f"BEFORE (raw=False) -- bg RGB {buggy_bg}")
    panel_b = label_panel(resized(fixed), f"AFTER (raw=True) -- bg RGB {fixed_bg}")
    gap = 16
    combo = Image.new("RGB", (panel_a.width + gap + panel_b.width, target_h), (255, 255, 255))
    combo.paste(panel_a, (0, 0))
    combo.paste(panel_b, (panel_a.width + gap, 0))
    combo_path = OUT_DIR / f"{args.patient}_decoding_fix_comparison.png"
    combo.save(combo_path)
    print(f"\nSaved side-by-side comparison to {combo_path}")
    print(f"Saved individual full-resolution panels to {OUT_DIR}")


if __name__ == "__main__":
    main()
