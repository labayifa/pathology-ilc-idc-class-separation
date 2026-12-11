# Pathology Foundation Model Project

Frozen pathology foundation-model features (UNI2-h, Phikon-v2, Virchow2) vs. a
baseline ImageNet CNN, for Invasive Lobular Carcinoma (ILC) vs. Invasive
Ductal Carcinoma (IDC) classification on a balanced, site-grouped 348-patient
TCGA-BRCA cohort, with zero-shot external validation on the full matched
CPTAC-BRCA cohort (n=106). The paper, *Beyond Discrimination: Evaluating
Calibration and Predictive Reliability of Frozen Pathology Foundation-Model
Features Under Cohort Shift for ILC vs IDC Classification* (MIDL 2027
submission, under review), is in
[`paper/MIDL_Conference_Pathology_Paper_Reviewed.pdf`](paper/MIDL_Conference_Pathology_Paper_Reviewed.pdf).
See `results_expanded/results_summary.csv` for the complete sweep and
`results_cptac/` for the external evaluation.

**Headline result**: three frozen foundation models (UNI2-h, Phikon-v2,
Virchow2), each with a classifier head selected in-sample from 11 candidates
on internal cross-validation and then locked before external evaluation,
reach patient-level AUROC 0.930–0.939, statistically comparable to a fully
fine-tuned Inception-v3 CNN (Ektefaie et al. 2021, *npj Breast Cancer*: AUROC
0.920, 95% CI [0.845, 0.993]) on the same dataset and task, with zero
backbone gradient updates. A frozen ImageNet ResNet-18 baseline reaches only
0.828. Zero-shot evaluation on CPTAC-BRCA (no retraining, no threshold
tuning) largely preserves discrimination; `results_cptac/` holds the matched
backbone/head 2×2, the prior-odds calibration correction, ECE, a
prevalence-aware Platt recalibration, class-conditional conformal coverage,
and selective prediction. An earlier 109-patient, UNI2-h-only pilot of this
same protocol (`results/`) is superseded by the above.

## Repo structure

```
paper/           MIDL 2027 submission PDF (under review)
code/            Pipeline scripts (see "Reproducing the pipeline" below)
cohort/          Cohort definitions (patient IDs, classes, fold assignments;
                 TCGA 109-patient pilot and 348-patient expansion, CPTAC-BRCA)
results/         Original 109-patient pilot sweep (results_summary.csv + predictions)
results_expanded/  348-patient, 4-backbone sweep: results_summary.csv,
                 predictions/, experiments.db
results_cptac/   Zero-shot CPTAC-BRCA external evaluation (n=106): matched
                 2x2, baseline_cnn, LLM baselines, per-patient predictions
                 (predictions_n106/), and uncertainty/ (ECE, validated
                 recalibration, class-conditional conformal coverage,
                 selective prediction -- see code/cptac_uncertainty_eval.py)
notebooks/       Interactive slide exploration / preprocessing walkthrough
logs_diversity/  Training logs for the diversity-aware tile-selection sweep
research_notes/  Literature notes on ILC/IDC morphology descriptors
cptac_brca_ilc_idc_labels.csv  CPTAC-BRCA ILC/IDC labels used to build the
                 external cohort
```

**Not included** (by design, not oversight): raw whole-slide images, extracted
tile-feature tensors (`.pt` files), and model checkpoints. These are either
large binary derivatives of licensed, non-redistributable TCGA/CPTAC/
foundation-model data, or are fully regenerable from the steps below. See
"Data and licensing". Checkpoints and feature tensors are backed up to
private Hugging Face dataset repositories (not part of this public repo) for
the author's own reproducibility purposes; available on request.

## Data and licensing

This repository's own code is MIT-licensed (see `LICENSE`).

- **TCGA-BRCA slides**: public, from the NCI Genomic Data Commons (GDC),
  under TCGA's standard data use policy. Downloaded via `code/download_tcga.py`
  (async, resumable, md5-verified) using `code/select_cohort.py`'s cohort
  definition and a GDC manifest.
- **CPTAC-BRCA slides**: public, obtained from NCI's Imaging Data Commons
  (IDC) as DICOM Slide Microscopy objects (CC-BY 4.0), via
  `code/cptac_download.py`. No imaging is available through GDC for this
  cohort. A small number of slides use a JPEG-2000 transfer syntax that
  OpenSlide's DICOM backend cannot decode correctly out of the box; see
  `code/dicom_tiled_slide.py` for the custom per-frame decoder and the double-color-conversion bug it fixes.
- **UNI2-h** (Mahmood Lab), **Phikon-v2** (Owkin), **Virchow2** (Paige): each
  non-commercial/no-redistribution licensed, gated (institutional email or
  access request required). Used strictly as frozen feature extractors; no
  redistribution of weights or derived embeddings as part of this public
  repository.
- **Baseline features**: torchvision ResNet-18, ImageNet-pretrained, Apache
  2.0 / torchvision license.

## Reproducing the pipeline

All scripts live in `code/`. Python 3.11+ (3.13.18 used for the reported
run), see `code/requirements.txt` (pinned to the exact versions from that
run; `torch` was installed as `2.15.0+cu132` on the AWS GPU instance — the
CUDA build suffix is omitted from the pin since it's hardware-specific,
install the CPU/MPS build instead on a non-CUDA machine). Tiling/extraction
additionally needs OpenSlide (`pip install openslide-bin openslide-python`),
and, for CPTAC's DICOM slides specifically, `pip install pydicom
pylibjpeg pylibjpeg-openjpeg python-gdcm`.

### TCGA (primary cohort + sweep)

1. **Cohort selection** — `python select_cohort.py --tcga-dir <TCGA dir> --out ../cohort/cohort.csv --target-ilc 55`
   for the original 109-patient pilot (`cohort/cohort.csv`, already
   committed), or `--target-ilc 999` for the 348-patient expansion used
   throughout the paper (`cohort/cohort_expanded.csv`).
2. **Download slides** — `python download_tcga.py --cohort ../cohort/cohort_expanded.csv --out-dir <slide dir>`
   (idempotent/resumable), or `stream_cohort_expansion.py` for the batched
   download+extract+delete pipeline that never holds more than one batch of
   raw slides on disk at once.
3. **Tile + extract baseline_cnn/UNI2-h features** — `python tile_and_extract.py --cohort ../cohort/cohort_expanded.csv --slide-dir <slide dir> --out-dir <features dir>`.
4. **Add Phikon-v2/Virchow2 features** (same tile coordinates, reused) — `python extract_additional_models.py --features-dir <features dir> --slide-dir <slide dir>`.
5. **Fold assignment** — `python cv_folds.py --cohort ../cohort/cohort_expanded.csv --features-dir <features dir> --out ../cohort/folds_expanded.csv --n-folds 5 --n-seeds 5`
   (site-grouped, greedy bin-packed).
6. **Train + evaluate one config** — `python train_evaluate.py --config configs/<name>.yaml`
   (44 architecture configs: 4 backbones x 11 heads, see `configs/`). Logs to
   WandB, a SQLite experiment DB (`results_expanded/experiments.db`, not
   committed), and appends to `results_expanded/results_summary.csv`.
   Each (seed, fold) run now seeds weight initialization, dropout and GPU
   kernels (`seed_everything()`), so reruns reproduce exactly; the runs
   reported in the paper predate this and were not seeded, so reruns will
   not bit-match them.
7. **Run everything in parallel on one GPU** — `run_architecture_sweep_expanded.sh` /
   `run_additional_backbones_sweep.sh` orchestrate the full sweep with a
   bounded concurrency pool, skipping configs already present in
   `results_summary.csv`.
8. **Ablation grids** — `run_ablation_grids_expanded.sh` (SVM kernels, batch
   size) and `run_ablation_dropout_grid_expanded.sh` (dropout/optimizer/
   scheduler) expand a grid spec into per-combination configs under
   `configs/ablation_generated_expanded/` and run each.
9. **Ensemble experiments** — `python ensemble_predictions.py --run-names <config names>`.
10. **Exploratory LLM baseline** — `python llm_classifier.py --config configs/uni2h_llm.yaml`
    (local Qwen2.5-0.5B-Instruct, no external API).

### CPTAC-BRCA (zero-shot external validation)

11. **Build cohort** — `python cptac_build_cohort.py` (labels + IDC
    slide-microscopy matching; writes `cohort/cptac_cohort.csv`).
12. **Download slides** — `python cptac_download.py --cohort ../cohort/cptac_cohort.csv --slide-dir <slide dir>`.
13. **Extract features** — same `tile_and_extract.py` /
    `extract_additional_models.py` as above, pointed at the CPTAC cohort/
    slide directory; both fall back to `dicom_tiled_slide.py`'s custom
    decoder when OpenSlide's DICOM backend fails.
14. **Zero-shot evaluation** — `run_cptac_pipeline.sh` runs
    `cptac_external_eval.py` (every one of the 25 TCGA-trained checkpoints
    per backbone-head pair scores every CPTAC patient, unweighted mean) and
    `cptac_llm_external_eval.py` for the LLM baseline, appending to
    `results_cptac/results_summary.csv`.
15. **Calibration/uncertainty evaluation** — `python cptac_uncertainty_eval.py`
    operates entirely on the per-patient prediction CSVs steps 13-14 already
    wrote (no GPU, no checkpoints): ECE, a validated prevalence-aware
    recalibration, class-conditional conformal coverage, and selective
    prediction, writing CSVs + 2 figures to `results_cptac/uncertainty/`.
16. **Reader-stratified check** — `python cptac_reader_stratified.py` splits
    the CPTAC metrics by which decoder read each slide in the original
    extraction (OpenSlide vs. the custom reader; per-patient assignment from
    the DICOM transfer syntax in `cohort/cptac_reader.csv`), for both the
    original and the diversity-aware tile-selection pipelines
    (`results_diversity/`). Writes `results_cptac/uncertainty/reader_stratified.csv`.
    Note: the original extraction tried OpenSlide first and fell back to the
    custom reader; the current `open_slide_any()` (used for the
    diversity-aware re-extraction) sends every DICOM slide to the custom reader.

### Notes on the real run

The 348-patient sweep ran on an AWS g5.2xlarge (1x A10G), inside `tmux` so it
survived SSH disconnects. The CPTAC cohort's initial extraction pass failed
on 56/106 patients due to an OpenSlide DICOM-decoding limitation, later fully
resolved with a custom decoder (`dicom_tiled_slide.py`) that also fixed a
double color-space-conversion bug found during that work. All 106 CPTAC
patients and all 348+ TCGA patients now have complete, correctly-decoded
feature tensors. Training checkpoints keep only the best (by validation
AUROC) model per fold/seed; a full checkpoint re-run from these configs
reproduces the same results_summary.csv up to seed-dependent stochastic
training variance.
