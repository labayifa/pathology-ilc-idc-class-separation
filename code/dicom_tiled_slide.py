"""OpenSlide-compatible fallback for TILED_FULL DICOM SM objects that
OpenSlide's own DICOM backend can't decode -- specifically the JPEG 2000
transfer syntax (1.2.840.10008.1.2.4.91) with YBR_FULL_422 photometric
interpretation that affects 56/106 of the CPTAC-BRCA cohort's slides (see
notes/verification_log.md). Decodes individual frames lazily via pydicom +
pylibjpeg-openjpeg/gdcm, so a tile read only touches the handful of frames
it actually overlaps instead of materializing the whole (multi-GB
decompressed) slide.

Each CPTAC series directory holds several DICOM instances (pyramid levels)
with the same SeriesInstanceUID -- not just the one file named in the cohort
CSV. This picks the VOLUME-type instance with the most rows as the base
(full-resolution, native MPP) layer and the one with the fewest rows as a
thumbnail layer for tissue-mask generation, mirroring how OpenSlide exposes
level 0 / a cheap thumbnail for .svs files.
"""
from __future__ import annotations

import math
import threading
from pathlib import Path

import numpy as np
import pydicom
from PIL import Image
from pydicom.pixels import pixel_array


class DicomTiledSlide:
    def __init__(self, series_dir: Path):
        self.series_dir = Path(series_dir)
        volume_instances = []
        for f in sorted(self.series_dir.glob("*.dcm")):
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
        self._thumb_path, _ = volume_instances[0]
        self._base_path, _ = volume_instances[-1]

        self._base_ds = pydicom.dcmread(self._base_path)
        self._thumb_ds = pydicom.dcmread(self._thumb_path) if self._thumb_path != self._base_path else self._base_ds

        base_w = int(self._base_ds.TotalPixelMatrixColumns)
        base_h = int(self._base_ds.TotalPixelMatrixRows)
        self.level_dimensions = [(base_w, base_h)]

        spacing_mm = float(self._base_ds.SharedFunctionalGroupsSequence[0]
                            .PixelMeasuresSequence[0].PixelSpacing[0])
        self.properties = {"openslide.mpp-x": str(spacing_mm * 1000.0)}

        self._base_cols, self._base_rows = int(self._base_ds.Columns), int(self._base_ds.Rows)
        self._base_n_cols = math.ceil(base_w / self._base_cols)

        self._thumb_total_w = int(self._thumb_ds.TotalPixelMatrixColumns)
        self._thumb_total_h = int(self._thumb_ds.TotalPixelMatrixRows)
        self._thumb_cols, self._thumb_rows = int(self._thumb_ds.Columns), int(self._thumb_ds.Rows)
        self._thumb_n_cols = math.ceil(self._thumb_total_w / self._thumb_cols)

        self._frame_cache: dict[tuple[bool, int], np.ndarray] = {}
        # read_region() is called concurrently from a thread pool in
        # tile_and_extract.py's I/O-parallel path -- this plain dict's
        # read-check-write-evict sequence isn't atomic across bytecodes, so
        # without a lock concurrent calls can crash (dict mutated during
        # iteration in the evict line) or silently duplicate decode work.
        self._cache_lock = threading.Lock()

    def _frame(self, base: bool, index: int) -> np.ndarray:
        key = (base, index)
        with self._cache_lock:
            return self._frame_locked(base, index, key)

    def _frame_locked(self, base: bool, index: int, key: tuple[bool, int]) -> np.ndarray:
        if key not in self._frame_cache:
            ds = self._base_ds if base else self._thumb_ds
            # gdcm's JPEG 2000 decoder intermittently fails on this cohort's
            # frames (AttributeError in gdcm.py's _decode_frame); pylibjpeg
            # decodes every frame cleanly, so pin it rather than let pydicom
            # fall back to gdcm automatically.
            #
            # raw=True is essential, not optional: these files declare
            # PhotometricInterpretation=YBR_FULL_422, but the JPEG 2000
            # codestream's own internal MCT already outputs RGB, so
            # pydicom's default (raw=False) applies a SECOND YBR->RGB
            # conversion on top of already-RGB data. Verified against
            # CPTAC's own uncompressed reference thumbnail for this cohort:
            # raw=False turns a white background into (255, 121, 255)
            # (exactly the YCbCr->RGB formula applied to Y=Cb=Cr=255);
            # raw=True gives the correct near-(255, 255, 255).
            arr = pixel_array(ds, index=index, decoding_plugin="pylibjpeg", raw=True)
            if arr.ndim == 2:  # grayscale frame -- broadcast to RGB for a uniform canvas dtype
                arr = np.stack([arr] * 3, axis=-1)
            self._frame_cache[key] = arr
            # 64 was sized for a quick correctness check, not throughput --
            # measured against this cohort, some slides' base layer has tens
            # of thousands of frames (e.g. 01BR031: ~60,651), so a 64-slot
            # cache evicted and re-decoded the same frames repeatedly across
            # the ~3,000 candidate tiles a diversity-mode extraction reads.
            # Frames are small (~200KB each at this cohort's tile sizes) and
            # the cache is per-slide, freed when that patient's processing
            # ends, so 4096 slots (<1GB) is cheap on a 62GB-RAM machine.
            if len(self._frame_cache) > 4096:
                self._frame_cache.pop(next(iter(self._frame_cache)))
        return self._frame_cache[key]

    def _read_tiled_region(self, base: bool, x0: int, y0: int, w: int, h: int) -> Image.Image:
        tile_cols = self._base_cols if base else self._thumb_cols
        tile_rows = self._base_rows if base else self._thumb_rows
        n_cols = self._base_n_cols if base else self._thumb_n_cols
        total_w = self.level_dimensions[0][0] if base else self._thumb_total_w
        total_h = self.level_dimensions[0][1] if base else self._thumb_total_h

        x0 = max(0, min(x0, total_w - 1))
        y0 = max(0, min(y0, total_h - 1))
        x1 = min(x0 + w, total_w)
        y1 = min(y0 + h, total_h)

        col_start, col_end = x0 // tile_cols, (x1 - 1) // tile_cols
        row_start, row_end = y0 // tile_rows, (y1 - 1) // tile_rows

        canvas = np.zeros(((row_end - row_start + 1) * tile_rows,
                            (col_end - col_start + 1) * tile_cols, 3), dtype=np.uint8)
        for r in range(row_start, row_end + 1):
            for c in range(col_start, col_end + 1):
                idx = r * n_cols + c
                frame = self._frame(base, idx)
                canvas[(r - row_start) * tile_rows:(r - row_start + 1) * tile_rows,
                       (c - col_start) * tile_cols:(c - col_start + 1) * tile_cols] = frame

        off_x, off_y = x0 - col_start * tile_cols, y0 - row_start * tile_rows
        crop = canvas[off_y:off_y + (y1 - y0), off_x:off_x + (x1 - x0)]
        return Image.fromarray(crop)

    def read_region(self, location, level, size):
        x0, y0 = location
        w, h = size
        img = self._read_tiled_region(True, x0, y0, w, h)
        if img.size != (w, h):  # edge tile clipped by slide bounds -- pad like OpenSlide does
            padded = Image.new("RGB", (w, h))
            padded.paste(img, (0, 0))
            img = padded
        return img

    def get_thumbnail(self, size):
        full = self._read_tiled_region(False, 0, 0, self._thumb_total_w, self._thumb_total_h)
        full.thumbnail(size, Image.LANCZOS)
        return full


def open_slide_any(path: Path):
    """DICOM SM objects always go through the custom tiled-frame reader,
    never OpenSlide's own DICOM backend. This isn't just about the
    JPEG2000/YBR_FULL_422 slides OpenSlide can't decode at all (56/106 of
    the cohort): observed on a second environment (different
    openslide-python/libopenslide build) that OpenSlide's DICOM backend can
    also open a *single sibling instance* in isolation without raising --
    e.g. the low-res VOLUME/thumbnail frame set, reported as a tiny
    "generic-tiff" with no openslide.mpp-x at all -- rather than raising an
    exception that would trigger the fallback below. That's silent, not a
    crash: the file opens, native_mpp lookup fails, and the slide gets
    skipped instead of properly read. DicomTiledSlide's own VOLUME-instance
    selection (largest TotalPixelMatrixRows) and PixelSpacing-based MPP are
    already validated against this cohort (see module docstring), so for
    .dcm files, skip OpenSlide entirely rather than trust that it either
    fails loudly or doesn't open the wrong instance."""
    if path.suffix.lower() == ".dcm":
        return DicomTiledSlide(path.parent)
    import openslide
    return openslide.OpenSlide(str(path))
