"""WP3: builds the CPTAC-BRCA external-validation cohort CSV, kept entirely
separate from the TCGA cohort/pipeline (select_cohort.py, download_tcga.py,
cohort/cohort*.csv) -- this is a zero-shot external check on TCGA-trained
heads, not a training cohort, and must never be mixed into the TCGA
cohort files.

Matches your curated histology labels (cptac_brca_ilc_idc_labels.csv) against
the slide-microscopy (H&E) series actually available in NCI's Imaging Data
Commons for the cptac_brca collection (GDC carries no imaging for CPTAC-3 at
all -- checked directly against the GDC API; IDC is the only source). For
patients with more than one section/series, prefers a series described as
"HE tumor_tissue" over plain "HE" -- same spirit as TCGA's one-DX-slide-per-
patient convention.

file_name is left BLANK here -- it's filled in by cptac_download.py after
the actual download, once each series' real (UUID-named) instance filename
on disk is known.

Usage:
    python cptac_build_cohort.py \
        --labels ../cptac_brca_ilc_idc_labels.csv \
        --out ../cohort/cptac_cohort.csv
"""
from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("cptac_build_cohort")

COLLECTION_ID = "cptac_brca"
FIELDNAMES = [
    "patient_id", "dx_class", "tss_site", "file_name",
    "series_instance_uid", "study_instance_uid", "series_description", "series_size_mb",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=Path("../cptac_brca_ilc_idc_labels.csv"))
    parser.add_argument("--out", type=Path, default=Path("../cohort/cptac_cohort.csv"))
    args = parser.parse_args()

    from idc_index import index
    idc = index.IDCClient()
    sm = idc.index[(idc.index["collection_id"] == COLLECTION_ID) & (idc.index["Modality"] == "SM")]

    with open(args.labels) as f:
        labeled = {r["PATIENT_ID"]: r["label"] for r in csv.DictReader(f) if r["label"] in ("ILC", "IDC")}
    log.info(f"{len(labeled)} labeled (non-EXCLUDE) patients in {args.labels}")

    rows = []
    n_missing = 0
    for patient_id, dx_class in labeled.items():
        psub = sm[sm["PatientID"] == patient_id]
        if len(psub) == 0:
            n_missing += 1
            continue
        tumor = psub[psub["SeriesDescription"] == "HE tumor_tissue"]
        pick = tumor.iloc[0] if len(tumor) > 0 else psub.iloc[0]
        rows.append({
            "patient_id": patient_id,
            "dx_class": dx_class,
            "tss_site": patient_id[:4],  # CPTAC case-prefix, nominal grouping only -- not a TCGA TSS code
            "file_name": "",  # filled in by cptac_download.py post-download
            "series_instance_uid": pick["SeriesInstanceUID"],
            "study_instance_uid": pick["StudyInstanceUID"],
            "series_description": pick["SeriesDescription"],
            "series_size_mb": f"{pick['series_size_MB']:.1f}",
        })

    rows.sort(key=lambda r: r["patient_id"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    from collections import Counter
    log.info(f"{len(rows)} patients written to {args.out}: {Counter(r['dx_class'] for r in rows)}")
    log.info(f"{n_missing} labeled patients have no slide-microscopy series in IDC's {COLLECTION_ID} collection")
    total_mb = sum(float(r["series_size_mb"]) for r in rows)
    log.info(f"estimated total download: {total_mb / 1024:.1f} GB")


if __name__ == "__main__":
    main()
