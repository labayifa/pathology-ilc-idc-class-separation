"""Validates diverse_tile_selection.py's selection algorithm on controlled
synthetic embeddings, since no real extracted tile-feature tensors are
available locally yet (external disk not mounted / not yet re-run).

Synthetic setup, designed to mimic a real slide's tile-embedding structure:
four Gaussian clusters standing in for distinct tissue-type modes, of very
unequal size -- one large, tight, near-duplicate-heavy cluster (a
homogeneous stroma-like region that would dominate a slide's tile count)
plus three smaller, more spread-out clusters (tumor, necrosis, and a rare
distinct region). A synthetic "tissue fraction" proxy score is constructed
to correlate with which cluster a tile is in (the dominant cluster scores
highest, as real homogeneous tissue often does on a raw Otsu-based tissue
fraction), so naive top-K-by-score selection is expected to pick almost
entirely from the dominant cluster.

Compares:
  (a) naive top-K by the tissue-fraction proxy (mimics tile_and_extract.py's
      current `candidates.sort(key=lambda c: -c[2])` behavior)
  (b) greedy farthest-point / coreset diversity selection (this file's
      select_tiles_two_stage)
on: per-cluster representation in the selected set vs. true cluster sizes,
and the quantitative coverage/spread metrics from diversity_metrics().
Saves a 2D PCA scatter (all candidates vs. each method's selection) to the
scratchpad for visual inspection.

This validates the *algorithm's* selection behavior on data with known
ground-truth structure, not performance on real pathology data -- that
needs real tile embeddings (see diverse_tile_selection.py's module
docstring for the integration point once those are accessible).
"""
from __future__ import annotations

import numpy as np

from diverse_tile_selection import diversity_metrics, select_tiles_two_stage

OUT_DIR = "/private/tmp/claude-501/s/290951570476/scratchpad"


def make_synthetic_slide(seed: int = 0):
    rng = np.random.default_rng(seed)
    d = 32

    # (n_points, center_scale, within-cluster std, tissue-fraction proxy mean/std)
    clusters = [
        ("dominant_stroma", 600, 0.0, 0.15, 0.93, 0.03),
        ("tumor", 150, 4.0, 0.6, 0.78, 0.08),
        ("necrosis", 100, -4.0, 0.7, 0.70, 0.08),
        ("rare_distinct", 50, 9.0, 0.8, 0.60, 0.10),
    ]

    embeddings, scores, labels = [], [], []
    for name, n, center_scale, std, score_mu, score_std in clusters:
        direction = rng.normal(size=d)
        direction /= np.linalg.norm(direction)
        center = direction * center_scale
        pts = center + rng.normal(scale=std, size=(n, d))
        embeddings.append(pts)
        scores.append(np.clip(rng.normal(score_mu, score_std, size=n), 0.0, 1.0))
        labels += [name] * n

    embeddings = np.concatenate(embeddings, axis=0)
    scores = np.concatenate(scores, axis=0)
    labels = np.array(labels)

    perm = rng.permutation(len(labels))
    return embeddings[perm], scores[perm], labels[perm]


def naive_topk(scores: np.ndarray, k: int) -> list[int]:
    return list(np.argsort(-scores)[:k])


def cluster_breakdown(labels: np.ndarray, selected_idx: list[int]) -> dict:
    sel_labels = labels[selected_idx]
    true_counts = {name: int((labels == name).sum()) for name in np.unique(labels)}
    sel_counts = {name: int((sel_labels == name).sum()) for name in np.unique(labels)}
    return {name: (sel_counts[name], true_counts[name]) for name in true_counts}


def main():
    embeddings, scores, labels = make_synthetic_slide(seed=0)
    n, k = len(labels), 200
    print(f"Synthetic candidate pool: n={n}, selecting k={k}")
    print(f"True cluster sizes: {[(name, int((labels==name).sum())) for name in np.unique(labels)]}\n")

    naive_idx = naive_topk(scores, k)
    diverse_idx = select_tiles_two_stage(scores, embeddings, max_tiles=k, metric="euclidean")

    print("=== Cluster representation: selected / true-total ===")
    print(f"{'cluster':<18}{'naive top-K':<18}{'diversity-selected'}")
    naive_bd = cluster_breakdown(labels, naive_idx)
    diverse_bd = cluster_breakdown(labels, diverse_idx)
    for name in naive_bd:
        n_sel, n_true = naive_bd[name]
        d_sel, _ = diverse_bd[name]
        print(f"{name:<18}{f'{n_sel}/{n_true}':<18}{f'{d_sel}/{n_true}'}")

    print("\n=== Coverage/spread metrics (lower coverage_radius = better coverage) ===")
    naive_metrics = diversity_metrics(embeddings, naive_idx)
    diverse_metrics = diversity_metrics(embeddings, diverse_idx)
    for key in naive_metrics:
        print(f"{key:<22} naive={naive_metrics[key]:<12.4f} diverse={diverse_metrics[key]:.4f}")

    # PCA (via SVD, no sklearn dependency) to 2D for a visual sanity check.
    centered = embeddings - embeddings.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    coords_2d = centered @ vt[:2].T

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, idx, title in [
        (axes[0], naive_idx, f"Naive top-K by tissue-fraction proxy (k={k})"),
        (axes[1], diverse_idx, f"Greedy farthest-point diversity selection (k={k})"),
    ]:
        ax.scatter(coords_2d[:, 0], coords_2d[:, 1], s=8, c="lightgray", label="all candidates")
        ax.scatter(coords_2d[idx, 0], coords_2d[idx, 1], s=14, c="crimson", label="selected")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8, loc="upper right")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Synthetic tile-embedding selection: naive vs. diversity-aware", fontsize=12)
    fig.tight_layout()
    out_path = f"{OUT_DIR}/diverse_tile_selection_demo.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved comparison plot to {out_path}")


if __name__ == "__main__":
    main()
