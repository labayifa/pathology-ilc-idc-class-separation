"""WP5 follow-up: add Phikon-v2 + Virchow2 features to the 348-patient
cohort's existing .pt files (which already have baseline_cnn + uni2h), by
re-downloading each slide just long enough to re-read its already-saved
tile_coords through extract_additional_models.py, then deleting it --
mirrors stream_cohort_expansion.py's pipelining (223GB of raw slides for
all 348 patients won't fit alongside everything else on this VM's disk at
once, so never more than ~2 batches' worth is held).

Idempotent same way as the rest of the pipeline: a patient already carrying
both "phikon_v2" and "virchow2" keys in its .pt is skipped, so a crash
mid-batch just resumes on rerun.

Usage:
    python stream_additional_model_extraction.py \
        --full-cohort ../cohort/cohort_expanded.csv \
        --slide-dir /data/tcga_slides_additional \
        --features-dir /data/features \
        --batch-size 20
"""
from __future__ import annotations

import argparse
import csv
import logging
import subprocess
import sys
from pathlib import Path

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("stream_additional_model_extraction")


def write_batch_csv(path: Path, fieldnames: list[str], batch: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(batch)


def start_download(batch_csv: Path, slide_dir: Path, concurrency: int) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "download_tcga.py", "--cohort", str(batch_csv),
         "--out-dir", str(slide_dir), "--concurrency", str(concurrency)],
    )


def already_done(features_dir: Path, patient_id: str) -> bool:
    pt_path = features_dir / f"{patient_id}.pt"
    if not pt_path.exists():
        return False
    data = torch.load(pt_path, weights_only=False, map_location="cpu")
    return "phikon_v2" in data["features"] and "virchow2" in data["features"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-cohort", type=Path, default=Path("../cohort/cohort_expanded.csv"))
    parser.add_argument("--slide-dir", type=Path, required=True)
    parser.add_argument("--features-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--keep-raw", action="store_true", help="don't delete raw .svs after extraction (debug)")
    args = parser.parse_args()

    args.slide_dir.mkdir(parents=True, exist_ok=True)

    with open(args.full_cohort) as f:
        rows = list(csv.DictReader(f))
    fieldnames = list(rows[0].keys())

    pending = [r for r in rows if not already_done(args.features_dir, r["patient_id"])]
    log.info(f"{len(pending)}/{len(rows)} patients still need phikon_v2/virchow2 "
             f"({len(rows) - len(pending)} already done)")
    if not pending:
        log.info("Nothing to do.")
        return

    n_batches = (len(pending) + args.batch_size - 1) // args.batch_size
    batches = [pending[b * args.batch_size: (b + 1) * args.batch_size] for b in range(n_batches)]

    def batch_csv_path(b: int) -> Path:
        return args.slide_dir / f"_batch_cohort_{b}.csv"

    write_batch_csv(batch_csv_path(0), fieldnames, batches[0])
    log.info(f"=== batch 1/{n_batches}: downloading {len(batches[0])} slides (prefetch) ===")
    pending_download = start_download(batch_csv_path(0), args.slide_dir, args.concurrency)

    for b in range(n_batches):
        batch = batches[b]
        csv_path = batch_csv_path(b)

        retcode = pending_download.wait()
        if retcode != 0:
            raise subprocess.CalledProcessError(retcode, pending_download.args)
        log.info(f"=== batch {b + 1}/{n_batches}: download complete ===")

        next_download = None
        if b + 1 < n_batches:
            write_batch_csv(batch_csv_path(b + 1), fieldnames, batches[b + 1])
            log.info(f"=== batch {b + 2}/{n_batches}: downloading {len(batches[b + 1])} slides "
                     f"(prefetching during batch {b + 1}'s extraction) ===")
            next_download = start_download(batch_csv_path(b + 1), args.slide_dir, args.concurrency)

        log.info(f"=== batch {b + 1}/{n_batches}: extracting phikon_v2 + virchow2 ===")
        subprocess.run(
            [sys.executable, "extract_additional_models.py",
             "--features-dir", str(args.features_dir), "--slide-dir", str(args.slide_dir)],
            check=True,
        )

        if not args.keep_raw:
            deleted = 0
            for r in batch:
                p = args.slide_dir / r["file_name"]
                if p.exists():
                    p.unlink()
                    deleted += 1
            log.info(f"batch {b + 1}/{n_batches}: deleted {deleted} raw slide(s)")

        csv_path.unlink(missing_ok=True)
        pending_download = next_download

    log.info(f"All {n_batches} batch(es) complete.")


if __name__ == "__main__":
    main()
