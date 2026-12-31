# Result ledgers

## R53 · Indoor SPAN8 fine-tuning and false alarms

[Report](../docs/research/round53_indoor.md) · [Reproduction](../docs/research/round53_reproduce.md) · [Protocol](round53/protocol.json) · [Audit](round53/audit.json) · [Checkpoint hashes](round53/tables/checkpoints.csv) · [Class metrics](round53/tables/val.csv) · [Per-image records](round53/tables/val_images.csv) · [Paired changes](round53/tables/val_deltas.csv) · [Examples](round53/tables/val_cases.csv) · [Training](round53/tables/training.csv) · [Timing](round53/tables/timing.json) · [File hashes](round53/SHA256SUMS)

Five checkpoints share 104 validation images and four output rules, including a calibration sensitivity check. Each directory contains per-image confusion matrices, prediction hashes, calibration parameters and summaries. The [200-step decision](round53/gate200.json) continued both arms. The [400-step decision](round53/gate400.json) retained C0. No Area5 scores were generated. Run `python -B scripts/paper/round53_verify.py verify` from the repository root with NumPy.

## R52 · PalmCity frozen replication

[Report and commands](../docs/research/round52_palmcity.md) · [Cross-domain figure](round52/transfer.svg) · [Plan and class mapping](round52/design.json) · [Intake audit](round52/audit.json) · [Neighbor review](round52/review.json) · [Protocol](round52/protocol.json) · [Prediction digests](round52/predictions.json) · [Native counts](round52/paired.npz) · [Paired metrics](round52/metrics.json) · [Independent checks](round52/checks.json)

All 84 public validation images use the frozen R44/R49 methods. The 13-class PIERS mapping differs from the official challenge taxonomy. One pair of neighboring views was retained and also analyzed as one sampling unit. Geographic independence is unresolved.

## R51 · Mechanism and risk diagnostics

[Report and commands](../docs/research/round51_diagnostics.md) · [Figure](round51/diagnostics.svg) · [Design](round51/design.json) · [Protocol](round51/protocol.json) · [Selection and mask digests](round51/predictions.json) · [Native counts](round51/paired.npz) · [Effects](round51/metrics.json) · [Screening decisions](round51/audit.json)

- [I1 cost boundaries](round51/i1.json) · [Per-image harm counts](round51/harm.json) · [I3 order and phase](round51/i3.json)
- [Timing plan](round51/timing_plan.json) · [Online costs](round51/timing.json) · [PalmCity filename inventory](round51/inventory.json)

Reuses R50 cohorts for exploratory analysis. No candidate met all four CVRG risk and quality criteria. R52 uses the original policies.

## R50 · Sparse memory transfer and diagnostics

[Study and replay commands](../docs/research/round50_memory.md) · [Figure](round50/diagnostics.svg) · [I1 weighting and absent-class area](round50/i1.json) · [I3 regional decomposition](round50/i3.json)

- I2 experiments on 176 existing panoramas with nine policies and two text settings. [Design](round50/i2/design.json) · [Protocol](round50/i2/protocol.json) · [Prediction digests and selection statistics](round50/i2/predictions.json) · [Native counts](round50/i2/paired.npz) · [Paired metrics](round50/i2/metrics.json) · [Class mix and conditional confusion](round50/i2/decomposition.json)
- Post-hoc timing with 160 online CLIP views. [Queue and order](round50/i2/timing_plan.json) · [Latency, energy and output checks](round50/i2/timing.json)

The CVRG-Pano transfer loss shrinks with tiled sampling at fixed budget. Alarms increase and the DensePASS100 gain remains uncertain. These exploratory results leave the original defaults in place.

## CVRG-Pano external evaluation

[R48–49 study](../docs/research/round48_49_cvrg.md) · [Design](round48_49/cvrg/design.json) · [Protocol](round48_49/cvrg/protocol.json) · [38 predictions per image, hashes and acquisitions](round48_49/cvrg/predictions.json) · [Paired native counts](round48_49/cvrg/paired.npz) · [Image-level quality and risks](round48_49/cvrg/metrics.json) · [Independent checks](round48_49/cvrg/checks.json) · [Exclusive online timing](round48_49/cvrg/cost/metrics.json) · [Paired estimates](round48_49/cvrg/contrasts.svg)

One shared 76-image test set with unresolved site grouping. The R48 matched-budget recall criterion passed, with a new alarm versus vision alone. The R49 matched-window mIoU criterion did not pass.

## External panorama intake

[R47 CVRG-Pano audit](../docs/research/round47_cvrg.md) · [Official test IDs and screening rules](round47/cvrg_intake/design.json) · [Per-image hashes, label counts and overlap checks](round47/cvrg_intake/audit.json). All 76 test images have fine labels. Site independence remains unverified. This intake ledger contains no model scores. See R48–49 above for the subsequent evaluation.

[R42–46 theory and evidence map](../docs/research/round42_46_theory.md) distinguishes pixel edit quotas, CLIP view budgets and selective propagation. It synthesizes existing ledgers without changing their primary comparisons.

## Selective propagation

[R46 study](../docs/research/round46_propagation.md) · [Design](round46/i1_propagation/design.json) · [Inputs](round46/i1_propagation/protocol.json) · [Prediction hashes](round46/i1_propagation/predictions.json) · [Native counts](round46/i1_propagation/paired.npz) · [Quality and risks](round46/i1_propagation/metrics.json) · [Online cost](round46/i1_propagation/cost/metrics.json) · [Post-hoc allocation analysis](round46/i1_propagation/allocation.json)

## On-demand text acquisition

[R45 study](../docs/research/round45_demand.md) · [Design](round45/i1_demand/design.json) · [Inputs](round45/i1_demand/protocol.json) · [Selections and hashes](round45/i1_demand/predictions.json) · [Paired counts](round45/i1_demand/paired.npz) · [Quality and recall controls](round45/i1_demand/metrics.json) · [Online timing](round45/i1_demand/cost/metrics.json)

## Joint system evaluation

[R44 matched 12-window factorial experiment](../docs/research/round44_joint.md) · [Design](round44/joint_system/design.json) · [Label-free pilot hashes](round44/joint_system/smoke.json) · [Historical support counts](round44/joint_system/support.json) · [Input manifest](round44/joint_system/protocol.json) · [Frozen masks](round44/joint_system/predictions.json) · [Batch-one differences](round44/joint_system/online.json) · [Paired counts](round44/joint_system/paired.npz) · [Quality and interactions](round44/joint_system/metrics.json) · [Online timing](round44/joint_system/cost/metrics.json)

Rounds 25–40 overlap across two research tracks. Use the experiment subdirectory, not the round number alone, to identify a ledger.

## Two-stage query gating

[R26–40 results and replay](../docs/research/round26_40.md) · [I1 theory](../docs/research/i1_theory.md) · [Teacher](round26/i1_scores/) · [Fold parameters](round35/i1_lazy/) · [Flexible fallback](round36/i1_envelope/) · [Adjacent ranks](round37/i1_sandwich/) · [Counterexample](round38/i1_counterexample/) · [Switches](round39/i1_value/) · [Matched controls](round40/i1_pairing/)

[R25](round25/i1_consensus/) · [Which false alarms can gate fusion resolve?](../docs/research/round25_i1_consensus.md)

## Panoramic observation and pixel correction

[I1 replacement frames, allocation and placement](../docs/research/round39_43.md) · [R39](round39/i1_frames/) · [R40](round40/i1_matched/) · [R41](round41/i1_decompose/) · [R42](round42/i1_allocation/) · [R43](round43/i1_prefix/)

[I1 support-constrained recall and theory](../docs/research/i1_focus_20261229.md) · [R37 out-of-fold baseline](round37/i1_oof/) · [R38 constrained decisions](round38/i1_guard/)

[I1 native segmentation and matched controls](../docs/research/round34_36.md) · [R34](round34/i1_sam/) · [R35](round35/i1_dense/) · [R36](round36/i1_residual/)

[I1 proposals, blind spots and verification](../docs/research/round29_33.md) · [R29](round29/i1_proposals/) · [R30](round30/i1_fusion/) · [R31](round31/i1_blindspot/) · [R32](round32/i1_review/) · [R33](round33/i1_context/)

[R28 independent text localization and matched edits](../docs/research/round28.md) · [R28 proposals, cell counts and decisions](round28/i1_grid/)

[R27 local text ranking and exploratory abstention](../docs/research/round27.md) · [R27 actions, counts and decisions](round27/i1_local/)

[R26 I1 query alignment and shifted controls](../docs/research/round26.md) · [R26 views, gates and metrics](round26/i1_queries/)

[R25 fixed-budget I2 and I3 controls](../docs/research/round25.md) · [R25 counts and protocol](round25/)

## Shared baselines

[I1 replay and model comparisons](../docs/research/round17_24.md) · [R17](round17/) · [R18](round18/) · [R19](round19/) · [R20](round20/) · [R21](round21/) · [R22](round22/) · [R23](round23/) · [R24](round24/)

Compact, versionable records of every number reported in the paper. These
files are the *outputs*; `experiments/` holds the *code* that produced them.

Nothing here is a raw prediction dump — per-image predictions and caches are
large and are regenerated by rerunning the pipeline. What is stored is the
per-image metric ledgers, the aggregate reports, the protocol records and the
environment/fingerprint evidence needed to trust the numbers.

| Directory | Run | What it holds |
|---|---|---|
| `I1_densepass/` | `I1-densepass-20261107_121457` | Innovation-1 main experiment on DensePASS100 |
| `I1_collab/` | `I1-collab-20261106_213607` | Collaboration (text↔semantic) experiments, incl. the gated variants |
| `E0/` | `E0-effective-start` | Baseline OmniSAM-S evaluation |
| `I2_I3/` | I2 / I3 run records | Innovation-2 and Innovation-3 run records |

## I1_densepass — the main ledger

| File | Contents |
|---|---|
| `FINAL_STATUS.json` | Final state of the run |
| `protocol.json` | **The protocol of record**: splits, seeds, optimizer, budgets, checkpoint, GT mapping, and the explicit caveats (development set, no training-gain claim) |
| `final_method.json` | The frozen method description |
| `final_frozen_report.json` / `final_frozen_per_image.json` | Headline frozen-inference results, aggregate + per image |
| `core_report.json` / `core_per_image.json` | Core comparison results |
| `bounded_report.json` / `bounded_per_image.json` | Bounded-budget comparison results |
| `train160.json` / `val100.json` | The exact train/val manifests used (with `${PIERS_*}` placeholders) |
| `source_fingerprints.json` | SHA256 of every source file that produced the numbers |
| `source_snapshot/` | Those source files, byte-for-byte |
| `source_snapshot.tar.gz` | The same, as archived on the experiment machine |
| `environment_pip_freeze.txt` | Full `pip freeze` of the experiment environment |
| `environment_runtime.txt` | Python / torch / CUDA / GPU |
| `weights_checksums.txt` | Weight checksums and the dataset layout |
| `cooperation_checks.json`, `real_text_parity.json`, `text_error_diagnosis.json`, `smoke_semantic_comparison*.json` | Specific correctness checks |
| `performance.json`, `performance_v1.json`, `profile_wait.json` | Timing measurements |

### Verify the code matches the numbers

```bash
python scripts/piers/verify_result_fingerprints.py
```

This hashes `source_snapshot/` against `source_fingerprints.json` and must
report `14/14 files match`. If it does, the code in this repository is
provably the code that produced these numbers.

## Reading order

1. `protocol.json` — what was run, under what protocol, what is and is not claimed
2. `FINAL_STATUS.json` — the final state
3. `final_frozen_report.json` — the headline numbers
4. `*_per_image.json` — per-image detail behind the aggregates
