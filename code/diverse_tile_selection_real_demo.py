"""Re-runs the naive-top-K vs. diversity-selection comparison from
diverse_tile_selection_demo.py on real extracted tile features instead of
synthetic data.

Scope limitation (read before trusting the numbers): tile_and_extract.py's
tile_grid_for_slide() already ranks all tissue-passing candidates by tissue
fraction and keeps only the top MAX_TILES=1000 *before* any embedding is
computed -- so an extracted .pt feature file only ever contains that
already-capped set, never the larger uncapped candidate pool a real
deployment of select_tiles_two_stage() would prefilter from (re-creating
that pool would mean re-running slide tiling/extraction with a much larger
cap, which needs the original slide images and GPU time, not just these
feature files). This script instead asks a narrower, still real-data
question: within a slide's already-tissue-filtered 1000 tiles, does
further reducing to a smaller budget K by tissue fraction alone pick a
more redundant (embedding-space-clustered) subset than picking the same K
via diversity selection? That is directly checkable from these files.

Usage: python diverse_tile_selection_real_demo.py [patient_id ...]
Defaults to a small fixed sample of patients across different tss_sites and
both classes if none are given.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from diverse_tile_selection import diversity_metrics, greedy_farthest_point_selection

FEATURES_DIR = Path("/Volumes/Carmel Disk/Cancer_Data_Carmel/Pathology_Project/features")
OUT_DIR = Path("/private/tmp/claude-501/s/290951570476/scratchpad")
K = 200
BACKBONE = "uni2h"

DEFAULT_PATIENTS = ["TCGA-A2-A04P", "TCGA-A2-A04R", "TCGA-A2-A0CK"]


def naive_topk(tissue_fraction: np.ndarray, k: int) -> list[int]:
    return list(np.argsort(-tissue_fraction)[:k])


def run_one(patient_id: str):
    path = FEATURES_DIR / f"{patient_id}.pt"
    d = torch.load(path, map_location="cpu", weights_only=False)
    tissue_fraction = d["tissue_fraction"].numpy()
    embeddings = d["features"][BACKBONE].numpy()
    n = d["n_tiles"]
    print(f"\n=== {patient_id} ({d['dx_class']}, site {d['tss_site']}): "
          f"n_tiles={n}, {BACKBONE} dim={embeddings.shape[1]} ===")
    print(f"tissue_fraction range within this already-capped set: "
          f"[{tissue_fraction.min():.3f}, {tissue_fraction.max():.3f}], mean={tissue_fraction.mean():.3f}")

    naive_idx = naive_topk(tissue_fraction, K)
    diverse_idx = greedy_farthest_point_selection(
        embeddings, k=K, init="best_score", scores=tissue_fraction, metric="cosine"
    )

    naive_metrics = diversity_metrics(embeddings, naive_idx, metric="cosine")
    diverse_metrics = diversity_metrics(embeddings, diverse_idx, metric="cosine")
    print(f"{'metric':<22}{'naive top-K':<15}{'diversity'}")
    for key in naive_metrics:
        print(f"{key:<22}{naive_metrics[key]:<15.4f}{diverse_metrics[key]:.4f}")

    overlap = len(set(naive_idx) & set(diverse_idx))
    print(f"overlap between the two selected sets: {overlap}/{K} tiles in common")

    return {
        "patient_id": patient_id,
        "tile_coords": d["tile_coords"].numpy(),
        "embeddings": embeddings,
        "naive_idx": naive_idx,
        "diverse_idx": diverse_idx,
        "naive_metrics": naive_metrics,
        "diverse_metrics": diverse_metrics,
    }


def plot_results(results: list[dict]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(results), 3, figsize=(14, 4.2 * len(results)))
    if len(results) == 1:
        axes = axes[None, :]

    for row, r in enumerate(results):
        embeddings = r["embeddings"]
        coords = r["tile_coords"]
        centered = embeddings - embeddings.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        pca2 = centered @ vt[:2].T

        for col, (idx, title) in enumerate([
            (r["naive_idx"], "naive top-K (tissue fraction)"),
            (r["diverse_idx"], "diversity selection"),
        ]):
            ax = axes[row, col]
            ax.scatter(pca2[:, 0], pca2[:, 1], s=6, c="lightgray")
            ax.scatter(pca2[idx, 0], pca2[idx, 1], s=10, c="crimson")
            ax.set_title(f"{r['patient_id']}: {title}\n(UNI2-h embedding PCA)", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])

        # Third column: where on the slide (spatial coords) each method's
        # picks land, naive in blue, diversity in orange, for a sanity check
        # that diversity selection isn't just picking spatial outliers.
        ax = axes[row, 2]
        ax.scatter(coords[:, 0], coords[:, 1], s=6, c="lightgray")
        ax.scatter(coords[r["naive_idx"], 0], coords[r["naive_idx"], 1], s=10, c="steelblue", alpha=0.6, label="naive")
        ax.scatter(coords[r["diverse_idx"], 0], coords[r["diverse_idx"], 1], s=10, c="darkorange", alpha=0.6, label="diverse")
        ax.invert_yaxis()
        ax.set_title(f"{r['patient_id']}: spatial location of picks", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        ax.legend(fontsize=7, loc="upper right")

    fig.tight_layout()
    out_path = OUT_DIR / "diverse_tile_selection_real_demo.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved comparison plot to {out_path}")


def main():
    patients = sys.argv[1:] or DEFAULT_PATIENTS
    results = [run_one(p) for p in patients]
    plot_results(results)


if __name__ == "__main__":
    main()
