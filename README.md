# Glomerular morphometry and deep-learning error in frozen and paraffin kidney sections

Code, trained models and measurements of a study by Kübra Nur Çalı Özçelik, Salih Taha Alperen Özçelik and Sema Timurkaan (manuscript, 2026).

Two questions are asked of whole-slide images of human kidneys. How does tissue preparation (fresh-frozen or formalin-fixed, paraffin-embedded, FFPE) change the measured size and density of glomeruli? And what happens to that comparison when a detector trained on one preparation does the measuring, and how little annotation repairs it?

- **Paired comparison:** 30 PAS sections of 16 HuBMAP donors with 7,034 manual outlines; eight donors have both preparations.
- **Model error and correction:** FFPE-trained, frozen-trained and mixed U-Nets; colour matching, AdaBN, strong stain variation and fine-tuning with one to four annotated frozen donors, tested on held-out donors.
- **Reading by histologists:** 160 blinded glomeruli, one joint consensus reading.
- **External test:** frozen and FFPE H&E sections of patients of three TCGA kidney projects; the rules were fixed beforehand (`metadata/tcga_protocol.md`).
- **Frozen cohort:** 35 donors with clinical data.

## Contents

| Path | Purpose |
|---|---|
| `config.py` | Input and output locations (environment variables) |
| `wsi_io.py`, `morphometry.py` | TIFF reader and glomerulus shape features in µm |
| `seg/` | Resampling to 1 µm/pixel, glomerulus U-Net (training, inference, validation), cross-preparation models, cortex U-Net, extension sections |
| `fm/` | Encoder embeddings, sclerosis classifier, preparation and donor probes, embedding alignment |
| `clinical_metrics.py`, `section_tables.py` | Section metrics (MGV, density, cortex area), donor and paired tables |
| `paired_analysis.py` | Mixed models and exact paired tests of the preparation effect |
| `section_thickness.py` | Largest bias that section thickness could add to the comparison (overprojection) |
| `cohort_analysis.py` | Clinical associations in the frozen cohort |
| `nuclear_ruler.py`, `seg/scale_check.py` | Nuclear-size check of the stated pixel size |
| `hubmap_provenance.py` | HuBMAP metadata: tissue blocks, scanners and donor links |
| `metadata/extension_sections.csv` | The 27 HuBMAP extension files (one excluded as a duplicate) |
| `preparation_shift/` | Analyses of all 30 annotated sections, model correction, reading form, TCGA (table below) |
| `metadata/tcga_cases.json`, `metadata/tcga_protocol.md` | TCGA patients with both preparations (GDC file identifiers) and the rules of the TCGA analysis |
| `results/` | Measurements and tables; `results/logs/` holds the printed statistics |
| `run_all.sh` | Full pipeline in order |

`preparation_shift/`:

| Script | Purpose |
|---|---|
| `sections.py` | The 30 sections with donor, preparation, pixel size, outlines, tissue and cortex |
| `get_zenodo.py`, `prep.py`, `patches.py` | Download, resampling, training patches |
| `paired.py`, `correction.py`, `ruler.py` | Manual paired comparison; fixed correction factor and cortical depth; nuclear-size check |
| `eval_existing.py`, `bias.py` | Preparation-specific models on every section and the difference they measure |
| `net.py`, `fewshot.py` | Training, inference and all correction approaches |
| `rescore.py`, `fewshot_stats.py`, `effect_recovery.py`, `compare_solutions.py` | Scores and tests of the correction experiment |
| `blind_sample.py`, `blind_template.html`, `blind_consensus.py` | Reading form (English version) and its analysis |
| `he_eval.py`, `tcga_*.py`, `svs_remote.py`, `remotezip.py` | H&E test and the TCGA analysis, reading only the needed pyramid level over HTTP |
| `cohort.py` | Frozen cohort with out-of-fold models and corrected cortex area |

## Data

| Dataset | Source | Set `...` to |
|---|---|---|
| HuBMAP "Hacking the Kidney" (20 WSIs, `train/`, `test/`, `HuBMAP-20-dataset_information.csv`) | [Kaggle](https://www.kaggle.com/competitions/hubmap-kidney-segmentation) | `KAGGLE_DIR` |
| HuBMAP PAS image pyramids listed in `metadata/extension_sections.csv` | [HuBMAP Data Portal](https://portal.hubmapconsortium.org) | `EXTRA_DIR` |
| Outlines of all 30 sections and ten further images | [Zenodo, doi:10.5281/zenodo.7729610](https://doi.org/10.5281/zenodo.7729610) | downloaded by `get_zenodo.py` |
| Annotated H&E regions | [Zenodo, doi:10.5281/zenodo.4299694](https://doi.org/10.5281/zenodo.4299694) | `WORK_DIR/he_roi` |
| TCGA-KIRC, -KIRP, -KICH slides | [GDC](https://portal.gdc.cancer.gov) | read online by `tcga_*.py` |
| AIDPATH glomeruli (`normal/`, `sclerosed/`) | [Mendeley Data, doi:10.17632/k7nvtgn2x6.3](https://doi.org/10.17632/k7nvtgn2x6.3) | `AIDPATH_DIR` |

Intermediate files (resampled images, predictions, models, embeddings) go to `WORK_DIR` (default `./work`). Defaults for all paths are under `./data`.

## Installation

```bash
conda create -n glom python=3.9
conda activate glom
pip install -r requirements.txt   # install the CUDA build of torch for your system
```

## Usage

`run_all.sh` lists every step. The main ones:

```bash
python seg/prep_1um.py                  # resample to 1 µm/pixel
python seg/train.py --fold 0            # one of four donor-grouped folds
python seg/infer.py                     # out-of-fold and ensemble segmentation
python seg/validate.py                  # agreement with manual outlines, per-glomerulus morphometry
python paired_analysis.py --input pred_glomerulus_morphometry.csv --tag _pred7 --cortex_only --no_vertex_cov \
  --paired 66999,67026,67112,67347,67548,68304,68555
python section_thickness.py             # section-thickness bias, uses results/ only
python cohort_analysis.py
```

The statistics run on the files in `results/` together with the cached images; training and embedding need a CUDA GPU.

## Trained models

The weights are attached to the [v1.0 release](../../releases/tag/v1.0): glomerulus U-Nets `fold0`–`fold3` (both preparations), `fold*_FFPE` and `fold*_fresh_frozen` (one preparation), and cortex U-Nets `cortex_fold0`–`cortex_fold3` and `cortex_fold-1` (all challenge WSIs). The [v2.0 release](../../releases/tag/v2.0) adds the FFPE-trained models fine-tuned with one annotated frozen donor (`ft_fold*_s*_k1`) and the models with strong stain variation (`strong_fold*`); `fewshot.py` trains the others. Place them in `WORK_DIR/models`.

## Results

Main files in `results/`:

- `manual_glomeruli30.csv`, `manual_sections30.csv`, `manual_paired.csv`: manual outlines of the 30 sections and the paired comparison
- `scores.csv`, `existing_models.csv`, `effect_by_model.csv`, `effect_recovery.csv`: every model on every test section and the preparation effect it finds
- `reader_consensus.csv`: joint reading by two histologists
- `tcga_full_patients.csv`, `tcga_full.csv`, `tcga_sensitivity.csv`: TCGA, per patient and summary
- `glomerulus_morphometry.csv`: manual outlines of the 15 sections used for training (3,785 glomeruli)
- `pred_glomerulus_morphometry_scl.csv`: automated outlines of the challenge WSIs with sclerosis probability (5,275)
- `extra_glomerulus_morphometry.csv`, `extra_section_metrics.csv`: HuBMAP extension sections
- `clinical_metrics_pred.csv`, `cohort_donors.csv`: section-level and donor-level metrics
- `seg_validation_*.csv`, `xprep_*.csv`, `cortex_oof.csv`: segmentation accuracy
- `paired_*.csv`, `mixed_model_results_*.csv`, `cohort_models.csv`, `table*.csv`: statistics
- `section_thickness_bias.csv`: excess (%) of a 10-µm section over a 2–5-µm section
- `fm_*.csv`: image-encoder analyses; `sclerosis_cv_models.csv`: sclerosis classifier (supplementary, not part of the paper)

Areas are in µm², volumes in µm³ and densities in glomeruli per mm² of cortex. `prep` is `fresh_frozen` or `FFPE`.

## License

Code: MIT. The images and annotations remain under the terms of their original datasets.

## Contact

Salih Taha Alperen Özçelik, Bingöl University, sozcelik@bingol.edu.tr
