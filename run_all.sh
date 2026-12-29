#!/usr/bin/env bash
# Full pipeline in the order used for the paper. Training and embedding need a CUDA GPU (about 10 h in total).
set -e
cd "$(dirname "$0")"
MODELS_FM="phikon phikon2 lunit midnight dinov2 imagenet_vitb"
TEST="2ec3f1bb9 3589adb90 57512b7f1 aa05346ff d488c759a"
W=${WORK_DIR:-work}

# metadata and manual outlines
python hubmap_provenance.py
python morphometry.py

# images at 1 µm/pixel, scale checks
python seg/prep_1um.py
python seg/prep_extra.py
python nuclear_ruler.py

# glomerulus segmentation: donor-grouped folds, mixed and single-preparation models
for k in 0 1 2 3; do
  python seg/train.py --fold $k
  python seg/train.py --fold $k --prep FFPE --epochs 20
  python seg/train.py --fold $k --prep fresh_frozen --epochs 20
done
python seg/infer.py
python seg/infer.py --suffix _FFPE --train_only
python seg/infer.py --suffix _fresh_frozen --train_only
python seg/validate.py
python seg/xprep_eval.py
for k in 0 1 2 3; do python seg/infer.py $TEST --force_fold $k; done
python seg/instrument_check.py

# cortex segmentation and extension sections
python seg/cortex.py prep
for k in 0 1 2 3 -1; do python seg/cortex.py train --fold $k; done
python seg/cortex.py eval
python seg/cortex.py predict
python seg/extra_measure.py

# foundation-model embeddings and the sclerosis classifier
python fm/download_models.py
python fm/embed.py hubmap results/pred_glomerulus_morphometry.csv $W/emb/pred $MODELS_FM
python fm/embed.py hubmap_norm results/pred_glomerulus_morphometry.csv $W/emb/prednorm $MODELS_FM
python fm/embed.py hubmap_jpeg results/pred_glomerulus_morphometry.csv $W/emb/predjpeg phikon lunit
python fm/embed.py aidpath $W/emb/aidpath $MODELS_FM
python fm/sclerosis.py cv $MODELS_FM
python fm/sclerosis.py apply phikon results/pred_glomerulus_morphometry.csv $W/emb/pred

# section metrics and statistics
python clinical_metrics.py results/pred_glomerulus_morphometry_scl.csv results/clinical_metrics_pred.csv
python section_tables.py
python paired_analysis.py --input pred_glomerulus_morphometry.csv --tag _pred7 --cortex_only --no_vertex_cov \
  --paired 66999,67026,67112,67347,67548,68304,68555
python paired_analysis.py --input glomerulus_morphometry.csv --tag _manual4_cortex --cortex_only
python section_thickness.py
python cohort_analysis.py
python fm/probe.py results/pred_glomerulus_morphometry.csv $W/emb/pred _raw $MODELS_FM
python fm/probe.py results/pred_glomerulus_morphometry.csv $W/emb/prednorm _reinhard $MODELS_FM
python fm/probe.py results/pred_glomerulus_morphometry.csv $W/emb/predjpeg _jpeg phikon lunit
python fm/mitigation.py results/pred_glomerulus_morphometry.csv $W/emb/pred $MODELS_FM

# comparison on all 30 annotated sections, correction of the FFPE-trained model, reading by histologists, TCGA
cd preparation_shift
python get_zenodo.py
python prep.py
python patches.py
python ruler.py
python paired.py
python correction.py
python eval_existing.py
python bias.py
python fewshot.py 0 1 base adabn reinhard strong ft ft_noreplay strong_ft
python rescore.py
python fewshot_stats.py 1
python effect_recovery.py 1
python compare_solutions.py
python cohort.py                # replaces cohort_*.csv
python blind_sample.py          # writes the forms and the key to WORK_DIR/review
# python blind_consensus.py     # needs the saved answers, WORK_DIR/review/answers_B.json
python he_eval.py mixed         # needs the regions of Zenodo 4299694 in WORK_DIR/he_roi
python tcga_get.py              # pilot of 40 patients
python tcga_infer.py mixed
python tcga_embed.py
python tcga_scan.py             # the other 520 patients (about 15 h); slides are read by HTTP range and not stored
python tcga_analysis.py
python tcga_sensitivity.py
python tcga_shape.py
