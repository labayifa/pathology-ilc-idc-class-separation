"""Diversity-aware tile selection, as an alternative/complement to
tile_and_extract.py's current tissue-fraction-only ranking
(tile_grid_for_slide: candidates.sort(key=lambda c: -c[2]); candidates[:MAX_TILES]).

Motivated by GeoSelect (Astruc et al., Earth-observation SSL data curation,
2026): select data that is diverse both locally (favor spatially/visually
rich tiles over near-uniform ones) and globally (avoid redundant,
near-duplicate tiles), using only a frozen encoder's own embeddings -- no
retraining, no labels.

Integration point: tile_and_extract.py currently selects which tiles to run
through the model *before* any embedding exists (coordinates + tissue
fraction only, since running the model on every tissue-passing candidate
would be wasteful). Diversity selection needs embeddings, so it is a
second-stage filter: extract a prefilter pool larger than MAX_TILES (e.g.
2-3x), then call select_diverse_tiles() on that pool's embeddings to pick
the final MAX_TILES. The tissue-fraction prefilter is not replaced, only
the within-prefilter-pool ranking is.

Status: prototype. Validated so far only on synthetic embeddings
(diverse_tile_selection_demo.py) -- real-tile-feature validation pending
access to extracted .pt feature tensors.
"""
from __future__ import annotations

import numpy as np


def _pairwise_sq_dists_to_point(points: np.ndarray, query: np.ndarray) -> np.ndarray:
    diff = points - query
    return np.einsum("ij,ij->i", diff, diff)


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return x / norms


def greedy_farthest_point_selection(
    embeddings: np.ndarray,
    k: int,
    init: int | str = "best_score",
    scores: np.ndarray | None = None,
    metric: str = "euclidean",
) -> list[int]:
    """Greedy k-center / coreset selection (Sener & Savarese 2018-style):
    repeatedly add the candidate farthest (in embedding space) from
    everything already selected, so the chosen set covers the embedding
    space rather than clustering in its densest region.

    Parameters
    ----------
    embeddings : [n, d] array, one row per candidate tile.
    k : number of tiles to select (k <= n).
    init : how to pick the first point.
        - "best_score": the candidate with the highest `scores` value
          (e.g. tissue fraction) -- seeds the diverse set with a known-good
          tile rather than an arbitrary one. Requires `scores`.
        - "random": a uniformly random candidate (reproducible only if the
          caller seeds numpy's global RNG beforehand).
        - an int: that candidate's index, used directly.
    scores : [n] array, required only when init="best_score".
    metric : "euclidean" or "cosine". Cosine first L2-normalizes rows, then
        reuses the Euclidean machinery (equivalent ordering to maximizing
        cosine distance for unit vectors).

    Returns
    -------
    Selected indices into `embeddings`, in selection order (index 0 is the
    seed). len == min(k, n).
    """
    n = embeddings.shape[0]
    k = min(k, n)
    if k <= 0:
        return []

    x = _normalize_rows(embeddings) if metric == "cosine" else embeddings

    if init == "best_score":
        if scores is None:
            raise ValueError('init="best_score" requires `scores`')
        seed = int(np.argmax(scores))
    elif init == "random":
        seed = int(np.random.randint(n))
    else:
        seed = int(init)

    selected = [seed]
    min_dist_sq = _pairwise_sq_dists_to_point(x, x[seed])
    min_dist_sq[seed] = -1.0  # never re-select

    for _ in range(k - 1):
        next_idx = int(np.argmax(min_dist_sq))
        if min_dist_sq[next_idx] < 0:
            break  # all remaining candidates already selected (k >= n edge case)
        selected.append(next_idx)
        new_dist_sq = _pairwise_sq_dists_to_point(x, x[next_idx])
        min_dist_sq = np.minimum(min_dist_sq, new_dist_sq)
        min_dist_sq[next_idx] = -1.0

    return selected


def select_tiles_two_stage(
    tissue_fraction: np.ndarray,
    embeddings: np.ndarray,
    max_tiles: int,
    prefilter_pool_size: int | None = None,
    metric: str = "cosine",
) -> list[int]:
    """Intended drop-in replacement for tile_and_extract.py's
    `candidates.sort(key=lambda c: -c[2]); candidates[:MAX_TILES]` step,
    once embeddings are available for a larger-than-MAX_TILES candidate pool.

    Stage 1 (unchanged from today): keep the `prefilter_pool_size`
    highest-tissue-fraction candidates (cheap, coordinate-only, decides
    which tiles are worth running the model on at all).
    Stage 2 (new): within that pool, diversity-select `max_tiles` via
    greedy_farthest_point_selection, seeded by the single best-tissue-
    fraction tile in the pool.

    Parameters
    ----------
    tissue_fraction : [n] array, one per candidate in the prefilter pool
        (already restricted to MIN_TISSUE_FRACTION-passing candidates).
    embeddings : [n, d] array, same order as tissue_fraction.
    max_tiles : final number of tiles to keep (tile_and_extract.py's
        MAX_TILES).
    prefilter_pool_size : if given and smaller than len(tissue_fraction),
        first restrict to the top-scoring this-many candidates before
        diversity selection (use this if Stage 1 was not already applied
        upstream). If None, assumes `tissue_fraction`/`embeddings` already
        are the prefilter pool.
    metric : passed through to greedy_farthest_point_selection.

    Returns
    -------
    Indices into the *input* arrays (post any prefilter_pool_size
    restriction) of the selected tiles.
    """
    if prefilter_pool_size is not None and prefilter_pool_size < len(tissue_fraction):
        pool_idx = np.argsort(-tissue_fraction)[:prefilter_pool_size]
        tissue_fraction = tissue_fraction[pool_idx]
        embeddings = embeddings[pool_idx]
    else:
        pool_idx = np.arange(len(tissue_fraction))

    selected_in_pool = greedy_farthest_point_selection(
        embeddings, k=max_tiles, init="best_score", scores=tissue_fraction, metric=metric
    )
    return [int(pool_idx[i]) for i in selected_in_pool]


def diversity_metrics(embeddings: np.ndarray, selected_idx: list[int], metric: str = "euclidean") -> dict:
    """Quantify how well `selected_idx` covers `embeddings`'s space, for
    comparing selection strategies. Lower coverage_radius_mean/max = better
    coverage (every candidate has a selected tile nearby); higher
    mean_pairwise_dist = selected set itself is more spread out."""
    x = _normalize_rows(embeddings) if metric == "cosine" else embeddings
    sel = x[selected_idx]

    # Coverage: for every candidate, distance to its nearest selected point.
    min_dist = np.full(x.shape[0], np.inf)
    for s in sel:
        d = np.sqrt(np.maximum(_pairwise_sq_dists_to_point(x, s), 0.0))
        min_dist = np.minimum(min_dist, d)

    # Spread: mean pairwise distance within the selected set itself.
    if len(sel) > 1:
        diffs = sel[:, None, :] - sel[None, :, :]
        sq = np.einsum("ijk,ijk->ij", diffs, diffs)
        iu = np.triu_indices(len(sel), k=1)
        mean_pairwise = float(np.sqrt(np.maximum(sq[iu], 0.0)).mean())
    else:
        mean_pairwise = 0.0

    return {
        "coverage_radius_mean": float(min_dist.mean()),
        "coverage_radius_max": float(min_dist.max()),
        "mean_pairwise_dist": mean_pairwise,
        "n_selected": len(selected_idx),
    }
