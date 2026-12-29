# Full TCGA scan: rules fixed on 2026-12-27, before any non-pilot patient was read

- Patients: all 520 remaining TCGA-KIRC/KIRP/KICH patients with a frozen "solid tissue normal" slide and an FFPE diagnostic slide,
  in the random order of seed 2026. The 40 pilot patients are not part of the primary analysis, because the rules were made on them.
- Slides: the largest file per preparation, read at 1 µm/pixel.
- Outlines: the four-fold mixed PAS model without any retraining (H&E test: 0.92 of non-sclerosed, 0 of sclerosed glomeruli found).
  Outlines under 6,000 µm² are dropped in both preparations.
- Tumour: Phikon tile classifier trained on pilot FFPE slides only (tcga_rule.py). Outlines inside tumour are dropped.
- **Primary**: log ratio of mean outline area, FFPE glomeruli >= 4 mm from tumour against frozen, patients with >= 10 outlines on each side;
  mean with 95% t interval, sign-flip test. Slides without any tumour area count as far.
- Secondary: median area; FFPE glomeruli < 2 mm from tumour against frozen; near against far within the FFPE slide; by project and by site.
- No interim testing. If the scan is stopped early, the reason and the number of patients reached are reported.
- The result is reported whatever its direction.
