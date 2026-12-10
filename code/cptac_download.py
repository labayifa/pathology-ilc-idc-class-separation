"""WP3: downloads the CPTAC-BRCA slides selected by cptac_build_cohort.py via
NCI's Imaging Data Commons (idc-index, backed by s5cmd) -- GDC's
download_tcga.py doesn't apply here since GDC carries no imaging for
CPTAC-3. Kept as its own script, separate from the TCGA download path, so
the two cohorts' acquisition code never shares a file.

idc.download_from_selection is itself idempotent (skips series already
present), but the per-series instance filenames are UUID-named and only
knowable after a download -- so after downloading, this script globs each
series' folder for its one real .dcm file and writes that path back into
the cohort CSV's file_name column (relative to --slide-dir), which is what
tile_and_extract.py (unmodified, reused as-is) needs to open each slide.

Usage:
    python cptac_download.py \
        --cohort ../cohort/cptac_cohort.csv \
        --slide-dir "/path/to/cptac_slides"
"""
from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("cptac_download")

COLLECTION_ID = "cptac_brca"
# Matches idc-index's own default template -- spelled out so this script's
# glob below knows exactly where to look.
DIR_TEMPLATE = "%collection_id/%PatientID/%StudyInstanceUID/%Modality_%SeriesInstanceUID"


def resolve_series_dir(slide_dir: Path, patient_id: str, study_uid: str, series_uid: str) -> Path:
    return slide_dir / COLLECTION_ID / patient_id / study_uid / f"SM_{series_uid}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", type=Path, default=Path("../cohort/cptac_cohort.csv"))
    parser.add_argument("--slide-dir", type=Path, required=True)
    args = parser.parse_args()

    with open(args.cohort) as f:
        rows = list(csv.DictReader(f))
    fieldnames = list(rows[0].keys())

    args.slide_dir.mkdir(parents=True, exist_ok=True)

    to_fetch = []
    for r in rows:
        series_dir = resolve_series_dir(args.slide_dir, r["patient_id"],
                                         r["study_instance_uid"], r["series_instance_uid"])
        dcm_files = list(series_dir.glob("*.dcm")) if series_dir.exists() else []
        dcm_files = [p for p in dcm_files if not p.name.startswith("._")]
        if not dcm_files:
            to_fetch.append(r)

    if to_fetch:
        log.info(f"{len(to_fetch)}/{len(rows)} series not yet on disk -- downloading")
        from idc_index import index
        idc = index.IDCClient()
        idc.download_from_selection(
            downloadDir=str(args.slide_dir),
            seriesInstanceUID=[r["series_instance_uid"] for r in to_fetch],
            dirTemplate=DIR_TEMPLATE,
            show_progress_bar=True,
        )
    else:
        log.info("all series already on disk")

    n_resolved = 0
    for r in rows:
        series_dir = resolve_series_dir(args.slide_dir, r["patient_id"],
                                         r["study_instance_uid"], r["series_instance_uid"])
        dcm_files = sorted(p for p in series_dir.glob("*.dcm") if not p.name.startswith("._")) \
            if series_dir.exists() else []
        if not dcm_files:
            log.warning(f"{r['patient_id']}: no .dcm files found after download in {series_dir}")
            continue
        # OpenSlide's DICOM backend auto-discovers sibling instances from any
        # one file in the series -- which one doesn't matter, so pick the
        # first for determinism.
        r["file_name"] = str(dcm_files[0].relative_to(args.slide_dir))
        n_resolved += 1

    with open(args.cohort, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    log.info(f"{n_resolved}/{len(rows)} patients resolved to a local file_name; cohort CSV updated in place")


if __name__ == "__main__":
    main()
