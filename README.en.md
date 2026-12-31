# PIERS · Text–Semantic Cooperation for Panoramic Segmentation

[简体中文](README.md) · **English**

[Agent entry](AGENTS.md) · [Handoff](docs/research/HANDOFF.md) · [Module skills](.agents/skills/)

### Research status · 2026-12-31 · R53

**[R53 · Short indoor fine-tuning study](docs/research/round53_indoor.md)** · [Class metrics](results/round53/tables/val.csv) · [CPU replay](docs/research/round53_reproduce.md). We retained the original indoor checkpoint. With I1 disabled and class-balanced calibration, mIoU on 104 SPAN8 validation panoramas was 57.376% at baseline, 56.722% after 400 additional ordinary cross-entropy updates and 56.312% after 400 class-weighted updates. The weighted model increased false-positive area for both absent classes under study (sofa and window). The validation criteria ruled out an Area5 rerun. Previously reported joint-system results remain unchanged.

### External validation and diagnostics · 2026-12-29 · R51–52

**[R52 · Frozen evaluation on PalmCity](docs/research/round52_palmcity.md)** (in Chinese) · [Cross-domain figure](results/round52/transfer.svg). Across all 84 validation images, 12 frozen paths were evaluated. At 12 windows, enabling all three modules changed mIoU from 56.013% to 55.198%, a difference of **−0.815** percentage points [−1.310, −0.020]. Holding the other two modules on, I1 raised positive-query recall by 0.293 points with seven new and one withdrawn alarm, I2 reduced mIoU by 0.763 points, and I3 increased seam mIoU by 1.854 points with an interval crossing zero. Intervals reflect paired image resampling. The number of independent sites is unknown.

**[R51 · Mechanisms and costs](docs/research/round51_diagnostics.md)** revisits DensePASS100 and CVRG-Pano. A two-path check prevented new alarms but the observed absent-class error area still grew. No candidate met all criteria. The original methods remain frozen.

### R50 · Sparse memory transfer

**[Sparse memory transfer study](docs/research/round50_memory.md)** (in Chinese) · [Figure](results/round50/diagnostics.svg). This exploratory study revisits DensePASS100 and the 76 CVRG-Pano test images. With text disabled and 128 positions per history window, tiled selection changed mIoU relative to the original policy by **+1.084** percentage points on CVRG-Pano (95% interval [+0.609, +1.589]) and −0.182 on DensePASS100 [−0.575, +0.409]. With full text, CVRG-Pano gained 0.916 points while absent-class alarms rose from 98 to 106. An isolated A800 test measured 15.35 ms less per image with similar energy use. All three defaults remain frozen.

### R48–49 · External validation

**[CVRG-Pano external evaluation](docs/research/round48_49_cvrg.md)** (in Chinese). Both tests use the same 76 images. Independent site counts remain unknown. R48 targeted 40-view sampling improved positive-query recall by **0.265 percentage points** over uniform sampling (95% interval [0.112, 0.433]) but introduced one new absence alarm versus vision alone. R49 full-system mIoU changed by **−0.365 points** [−0.951, +0.281] against the matched 12-window baseline, missing the primary criterion. With text enabled, sparse memory cost 1.021 points under circular observation, while circular layout gained 0.431 points under sparse memory. [Paired estimates](results/round48_49/cvrg/contrasts.svg)

### R47 · Intake and prior evidence

[R47 intake audit](docs/research/round47_cvrg.md) (in Chinese). All 76 official test images have matching fine masks and all 13 target classes are represented. Grouping the fine labels reproduces the official coarse masks pixel by pixel.

**[R42–46 theory: class competition, budget allocation and selective correction](docs/research/round42_46_theory.md)** (in Chinese). A common class margin connects pre-observation eligibility, decisions after text acquisition and rejection under interpolation uncertainty. Includes proofs, counterexamples and an evidence index.

[Selective propagation from 40 views](docs/research/round46_propagation.md): on DensePASS100, accepting 30.42% of proposals outside the selected cells reduced harmful edits there by 74.78% versus unrestricted propagation. Compared with editing only the selected cells, the net gain was 20,253 correct pixels, but positive-query recall rose by only 0.0253 percentage points (95% interval [−0.0236, +0.0695]). The primary test did not pass, and no advantage over quota-matched placement was established. No default change.

[Visual uncertainty for 40-view text acquisition](docs/research/round45_demand.md): on DensePASS100, targeted selection improved positive-query recall over uniform sampling at the same budget by 0.300 percentage points (95% interval [0.125, 0.516]). Both SynPASS intervals included zero. Against 160 views measured in the same run, mean latency fell from 744.03 to 687.34 ms and GPU energy fell by 10.72%. Peak memory stayed unchanged and DensePASS100 recall fell by 0.426 points. The full policy remains the reference.

[Joint system and eight-arm ablation](docs/research/round44_joint.md): 266 images evaluated. DensePASS100 mIoU was 60.531%, up 0.340 percentage points over the 12-window baseline (95% interval [−0.521, +0.967]); the primary test did not pass. Adding text to the sparse circular path improved positive-query recall by 0.856 points, with alarms falling from 120 to 117. Including online CLIP, the full system achieved a 1.68x speedup and used 43.01% less GPU energy per image than the original 18-window path on an exclusive A800. Peak allocated memory increased by 51.29% and DensePASS100 alarms rose from 101 to 117 versus that reference.

| Research question | Evidence to date | Reproduction and limits |
|---|---|---|
| I1: How does text guide corrections? | Five-fold out-of-fold DensePASS100: R38 improved positive-query recall by 0.580 percentage points. Full 13-class mIoU went from 60.295% to 60.511%, with an interval for the difference spanning zero. At matched edit counts, allocation across class pairs contributed more to recall than placement within pairs. | [Method and theory](docs/research/i1_focus_20261229.md) · [R39–43 mechanisms and replacement-frame counterexample](docs/research/round39_43.md) |
| I2: Which history should be read? | Sparse selection, original-coordinate rotary encoding and index reuse reduce memory reads. At 18 windows, indoor mIoU went from 37.645% to 42.554%; outdoor DensePASS100 went from 60.295% to 60.196%. | [Sparse memory theory](docs/research/round14_i2_theory.md) · [Matched controls](docs/research/i2_i3_summary.md) |
| I3: How should a fixed window budget cover a panorama? | Circular seam coverage improved some seam metrics. Together, I2 and I3 at 12 windows ran 2.49 times faster indoors and 3.64 times faster outdoors than the dense 18-window reference. All three outdoor full-image mIoU difference intervals included zero. | [Circular coverage theory](docs/research/round14_i3_theory.md) · [Indoor](docs/research/round15.md) · [Outdoor](docs/research/round16.md) |

I1 was disabled in the I2 and I3 timing runs above. These are not three-module results. Independent real-site validation remains open. [Experiment archive](results/README.md)

Rounds 25–40 have two parallel tracks: [two-stage gating](docs/research/round26_40.md) studies when to request evidence, while [pixel correction](docs/research/round39_43.md) studies which classes and positions receive edits. Cite both the track and the round number.

<details>
<summary>Research log and reproduction links through R43</summary>

**Two-stage gating · R25–40**

> **Rounds 26–40 · [Two-stage I1 decisions](docs/research/i1_theory.md)**　[Results](docs/research/round26_40.md) · [Adjacent-rank proof](docs/research/round37_i1_sandwich.md) · [Counterexample](docs/research/round38_i1_counterexample.md). Offline replay on the primary DensePASS100 split reduced extra feature requests from 955 to 60 and matched the full teacher's decisions. GPU savings remain unmeasured.

> **Round 25 · [Limits of hard gate fusion](docs/research/round25_i1_consensus.md)**　Ten of 13 persistent false alarms and 591 positive queries were accepted by all 15 strategies under all six partitions. Their binary decisions alone cannot distinguish these cases. Majority voting reduced alarms without losing recall in two of six partitions.

**Panoramic observation and pixel correction · R25–43**

> **Rounds 39–43 · I1 edit allocation** [Replacement frames, matched edits and all-budget analysis](docs/research/round39_43.md). At equal per-image edit counts on DensePASS100, joint ranking improved positive-query recall by 0.455 percentage points over semantic ranking: 0.405 from allocation across class pairs and 0.050 from placement within pairs. Allocation also contributed more in both SynPASS cohorts. This mechanism study does not establish universal segmentation gains.

> **Rounds 37–38 · I1 research focus** [Related work, support constraint and counterexample](docs/research/i1_focus_20261229.md). Five-fold out-of-fold DensePASS100 recall on positive queries rose by 0.580 points; absent alarms went from 101 to 100 with no new alarms observed. Full-image mIoU rose from 60.2954% to 60.5112%, with a paired interval including zero. Gains came from classes with existing semantic support.

> **Rounds 34–36 · I1 segmentation** [Original baseline, semantic calibration and text effects](docs/research/round34_36.md). R36 full-image mIoU changed by −0.007, +0.102 and +0.202 points versus matched `d18` on DensePASS40, SynPASS80 and SynPASS86. Only the last interval excluded zero. Absent-class alarms increased in all three cohorts. No default change.

> **Rounds 29–33 · I1 blind spots and verification** [Proposals, local segmentation and replay](docs/research/round29_33.md). On DensePASS40, conditional hit rate in cells with no predicted query support rose from 29.26% with semantic context to 35.11% with text added. The contrast with shifted words included zero. No consistent segmentation gain or default change.

> **Round 28 · Independent I1 localization** [Grid proposals and matched-budget edits](docs/research/round28.md). On DensePASS40, proposals covering 3.125% of the image per query captured 10.319% of missed pixels on a class-macro basis. They beat spatial and word shifts, but local edits did not consistently beat geometry. No default change.

> **Round 27 · I1 local corrections** [Matched edits and exploratory abstention](docs/research/round27.md). With abstention, matched prompts gained 840 net correct pixels on DensePASS40 versus 1,080 for geometry at the same budget. Full-image mIoU remained below the unedited baseline on both SynPASS cohorts. No default change.

> **Round 26 · I1 query alignment** [Person and vehicle audit](docs/research/round26.md) · [I2 and I3 evidence](docs/research/i2_i3_summary.md). Geometry, matched text and all 12 shifted controls produced the same nine alarms on labeled WildPASS support. The recall increase came from one query. The prior reference stands.

> **Round 25 · Fixed 12-view budget** [Spatial coverage and seam alignment](docs/research/round25.md). Coverage with low-uncertainty anchors improved full-image mIoU by 0.267 points on SynPASS80. The other two intervals included zero. The combined variant did not consistently beat R16 `s12`, which remains the reference.

**Shared baselines and earlier experiments**

> **Rounds 17–24 · I1 text evidence**　[Results and replay](docs/research/round17_24.md) · [CLIP removal](docs/research/round18_i1_clip.md) · [SynPASS](docs/research/round19_i1_domain.md) · [WildPASS](docs/research/round20_i1_wild.md) · [Adaptive crops](docs/research/round24_i1_adaptive.md)
>
> Removing the predicted region for CLIP scoring reduced false alarms by one and improved mean positive-query recall by 0.330 percentage points on the original DensePASS split. Only one of six splits met both targets. Relative to geometry alone, alarms fell on both transfer sets, but WildPASS recall fell 1.730 points. The previous dual head remains the reference. I2 and I3 benchmarks are unchanged.

> **Round 16 · Outdoor controls**　[Accuracy, seams, A800 costs and replay](docs/research/round16.md) · [I1 joint errors](docs/research/round16_i1_audit.md) · [Local adjacency](docs/research/round16_i1_local.md) · [Circular ranks](docs/research/round16_i1_yaw.md)
>
> [Original I3 with extra observations](docs/research/round16_extra.md)　Holding I2 fixed, DensePASS100 mIoU was 60.196%, 60.448% and 60.512% with zero, one and two extra views. Both SynPASS samples also improved over I2 alone, while remaining below the dense baseline.
>
> With I1 off, I2 + I3 changed full-image mIoU by −0.146, −0.089 and +0.361 percentage points on DensePASS100 and two disjoint SynPASS samples of 80 and 86 sites. All three intervals included zero. I3 alone improved seam mIoU by 1.842 and 1.298 points on the SynPASS samples. The combined path ran 3.64× faster than the dense baseline and used 62.72% less GPU energy per image on a matched 12-image benchmark.

> **Round 15 · Visual inference and optional text decisions**　[Results, peak attribution and inference](docs/research/round15.md) · [Scene and class breakdown](docs/research/round15_scope.md) · [I1 risk and errors](docs/research/round15_i1_utility.md) · [I1 joint decisions](docs/research/round15_i1_joint.md)
>
> [Matched joint results and yaw tests](docs/research/round15_overview.md) · [Dataset coverage](docs/research/round15_coverage.md) · [I1 context](docs/research/round15_i1_context.md)
>
> On 373 SPAN8 Area 5 panoramas the dense, I2, I3 and I2 + I3 paths scored 37.65%, 42.55%, 41.19% and 46.23% mIoU. On the A800, I2 + I3 with local buffers ran 2.49× faster than a storage-optimized dense control, using 53.24% less GPU energy per image and 1.49% less peak allocated memory (515.15 → 507.48 MiB). Fusion workspace explains most of the larger peak reduction reported in round 14.

> **Round 14 · Semantic inference only**　[Matched OmniSAM comparison](docs/research/round14.md) · [I1 theory](docs/research/round14_i1_theory.md) · [I2 theory](docs/research/round14_i2_theory.md) · [I3 theory](docs/research/round14_i3_theory.md)
>
> With the same indoor weights, I1 disabled and no new calibration, I2 + I3 raised mIoU from 37.65% to 46.23% on 373 Area 5 panoramas. On 12 paired images, mean A800 latency fell from 579.17 to 208.64 ms and peak allocated memory from 901.09 to 534.13 MiB. Edge hardware remains untested.

> **Research update · Round 13**　[Results and verification](docs/research/round13.md) · [Indoor adaptation](docs/research/round13_transfer.md) · [Seven scene types](docs/research/round13_rooms.md) · [Matched ablation](docs/research/round13_factor.md) · [Round 12](docs/research/round12_joint.md)
>
> With the released indoor checkpoint and LoRA frozen, we fitted output calibrators on 104 training-area images. Across 373 SPAN8 Area 5 images, 12-window mIoU rose from 46.23% to 53.09%, **2.37 points** above the older 18-window path with matched calibration. A class-balanced control reached 54.45%. On 12 paired images, mean A800 latency including macro calibration fell from 628.68 ms to 202.74 ms. This measures two software paths, including their different overheads. Text generation is excluded. Historical release results below retain their original protocols.

> **Research update · Round 11**　[Research findings](docs/research/round11.md) · [A800 benchmarks](docs/research/round11_gpu.md) · [Verification and inference](docs/research/round11_reproduce.md)
>
> On 100 DensePASS development images, adding local text evidence to a pixel-confidence control improved accuracy on ambiguous boundary candidates from 54.00% to 61.77% and whole-image 11-class macro IoU from 58.35% to 59.18%. The same 68 of 231 negative queries triggered alarms. In a separate 13-class semantic benchmark, a 10-view model with half-turn symmetry and indexed memory used a 42.82 MB checkpoint and took 362.96 ms per panorama on one A800, **2.69× faster** than the 18-view FP32 stream. The 8-bit file is restored to BF16 for inference. Timings exclude text proposal generation.

> **Research update · Round 10**　[Models and controls](docs/research/round10.md) · [Offline verification](docs/research/round10_reproduce.md) · [Round 9](docs/research/round9.md) · [Earlier experiments](docs/research/round6.md) · [Related work](docs/research/round9_related.md)
>
> With 18 forward passes per image and matched window weights, interleaved circular sweeps improved seam mIoU by **2.55 and 1.85 points** over linear sweeps on two disjoint SynPASS location sets. The seam includes 128 columns on each side. Most of the benefit came from crossing the seam. Whole-image gains were 0.33 and 0.75 points, with both intervals including zero. DensePASS gains remain uncertain. The original release tables below are unchanged.

A research and demonstration system built on OmniSAM, organized around **I1 bidirectional text–semantic cooperation, I2 on-demand sparse memory retrieval, and I3 budget-constrained seam re-observation**. Experiments cover outdoor cross-dataset transfer and indoor cross-scene adaptation.

**Main results:** WildPASS native8 mIoU **37.56% → 57.57% (+20.01 percentage points)**; indoor SPAN8 with the same checkpoint and LoRA **37.64% → 46.56% (+8.92 percentage points)**. The repository provides inference code, recomputable result ledgers, adaptation weights, figures, and a local web workbench.

[Three innovations](#innovations) · [Main results](#results) · [Indoor adaptation](#indoor) · [Controls and efficiency](#controls) · [Web demo](#web) · [Quick start](#start) · [Downloads](#artifacts) · [Evidence and limitations](#evidence)

![Matched outdoor and indoor mIoU comparisons](docs/assets/readme/results_overview.png)

*Each row uses its own dataset and label space. Compare within a row. Outdoor and indoor have different training settings; no cross-dataset mIoU average is reported.*

</details>

## 1. Overview and framework

Horizontal wrap-around, projection changes, overlapping windows, and category shifts affect semantic segmentation, text-specified segmentation, and consistency across panoramic views. PIERS adds textual evidence, memory selection, and seam observations to the OmniSAM semantic backbone, and exposes the research pipeline through an interactive workbench.

| Research problem | Approach | Completed evidence |
|---|---|---|
| A fixed head misses novel classes; text candidates can be unreliable | I1: calibrated reliability, bidirectional cooperation, open-vocabulary competition | Native-label comparisons and indoor complete-model comparison |
| Overlapping windows accumulate redundant history | I2: uncertainty ranking with class and boundary protection | Token audits, DensePASS controls, full-system toggle |
| ERP seam regions lack local context | I3: budgeted seam views and conservative fusion | B=0 identity, combination configurations, historical view controls |
| Predictions need interactive inspection and export | Local interface + SSH GPU service | Real jobs, GT scoring, exported masks, archived screenshots |

```mermaid
flowchart LR
    P["ERP panorama"] --> W["Wrap-around crops and bidirectional windows"]
    W --> V["OmniSAM semantic branch<br/>I2 sparse memory retrieval"]
    V --> S["I3 budgeted seam re-observation"]
    S --> F["Frozen semantic probabilities"]
    P --> T["Text-branch FoV crops"]
    Q["Category names / text queries"] --> D["Grounding DINO"]
    T --> D
    D --> M["SAM2 masks<br/>ERP remapping and cross-view association"]
    F --> C["I1 calibration and bidirectional gating"]
    M --> C
    C --> O["Semantic prediction + text-target masks"]
    O --> U["Workbench / scoring / export"]
```

**Comparison principle:** Each original/full pair shares its task's semantic checkpoint; the indoor pair also shares the LoRA and 8-class decoder. The complete model adds Grounding DINO, SAM2, calibrators, and seam views, with extra computation and resources disclosed separately. Both settings retain the same method family; indoor uses adapted task weights.

<a id="innovations"></a>
## 2. Three innovations

### I1 · Reliability-gated bidirectional text–semantic cooperation

**Objective:** Combine pixel-level semantic predictions with text-conditioned category coverage to reduce misses and unreliable detections.

- **Text → semantics:** Grounding DINO proposes boxes for category queries, and SAM2 generates masks. FoV visibility constraints, ERP remapping, and reliability assessment precede bounded correction of uncertain semantic regions. Open-vocabulary competition supports requested classes without a dedicated source-head channel.
- **Semantics → text:** Frozen semantic probabilities guide, rerank, or filter text candidates within explicit bounds. Guided masks are not fed back as new independent evidence.
- **Reliability calibration:** Outdoor uses source-domain calibrators; indoor 8-class calibrators are fitted on training-area calib104. Inference updates no model weights and excludes GT.

The released text branch is **Grounding DINO + SAM2**. The indoor main experiment does not use CLIP or the historical Stage2 text-alignment checkpoint.

**What the results show:** WildPASS curb, crosswalk, truck, and bus have no dedicated channel in the original 13-class source head. The complete model can predict them through text evidence. The +20.01 pp dataset gain belongs to the complete cooperation/open-vocabulary configuration, not a single substep.

![Per-class IoU on the eight native WildPASS categories](docs/assets/readme/wildpass_per_class.png)

Implementation: [text branch](src/piers_ljj/text/) · [cooperation and open vocabulary](src/piers_ljj/collaboration/) · [complete fusion](scripts/piers/full_model_fusion_v3.py) · [indoor calibration/fusion](scripts/piers/indoor_matched_finish.py)

### I2 · On-demand sparse memory retrieval

**Objective:** Select useful attention inputs from overlapping-window history while retaining uncertainty, rare categories, and boundaries under a budget.

The released configuration uses uncertainty ranking, class-protected quotas, and historical pseudo-label context. Rare-class information comes from training-side statistics. Other retrieval and budget-allocation research implementations are also retained.

| Setting | Dense maximum attention input | I2 maximum attention input | Input reduction |
|---|---:|---:|---:|
| Frozen outdoor | 32,768 tokens | 1,024 tokens | 32× |
| Indoor SPAN8 | 8,192 tokens | 512 tokens | 16× |

These are audited **maximum Memory Attention input lengths**. Dense history remains resident. Geometry and per-frame minimum quotas affect the ratio; the figures do not imply equivalent VRAM or end-to-end speed improvements.

**What the results show:** DensePASS I2-only obtains 60.1447% mIoU versus 60.2961% for original, a budget–accuracy trade-off. The isolated full-system I2 switch changes mIoU by −0.0663 pp, with a 95% interval crossing zero; see Section 5.

Implementation: [memory modules](src/piers_ljj/memory/) · [outdoor engine](scripts/piers/full_model_semantic.py) · [indoor engine](scripts/piers/indoor_matched_semantic.py)

### I3 · Budget-constrained seam re-observation

**Objective:** Supplement incomplete local context around the connected left/right ERP seam with a limited number of additional observations.

- Select extra wrap-around windows using semantic risk, coverage, and geometric constraints.
- The base bidirectional schedule has 18 semantic forwards; B=0/1/2 produces 18/19/20 forwards.
- Fuse conservatively; B=0 exactly recovers the base output.

**What the results show:** On the current DensePASS I2 backbone, B=0 → B=2 changes mIoU from **60.1447% → 60.5018%**, a **+0.3571 pp** difference. Historical standalone controls tied adaptive and uniform selection, so superiority over equal-budget uniform selection is not established.

Implementation: [seam policies](src/piers_ljj/seam/) · [released semantic engine](scripts/piers/full_model_semantic.py) · [indoor seam module](scripts/piers/indoor_seam_i3.py)

<a id="results"></a>
## 3. Main outdoor and indoor results

Metrics come from archived integer confusion matrices. **pp means percentage points; 95% CIs are paired image-bootstrap intervals for full-minus-original mIoU.** The two SynPASS settings use the same 1,690 images with different label spaces and inference configurations.

| Dataset / label space | Images | Original mIoU | Complete mIoU | Gain / pp | Gain 95% CI / pp |
|---|---:|---:|---:|---:|---:|
| DensePASS · standard mapped13 | 100 | 60.2961% | **60.8555%** | +0.5594 | [-0.1762, +1.3930] |
| WildPASS · native8 | 500 | 37.5572% | **57.5670%** | +20.0098 | [+16.3866, +23.2586] |
| SynPASS · native22 | 1,690 | 25.0723% | **25.6163%** | +0.5440 | [+0.3760, +0.7305] |
| SynPASS · mapped13 | 1,690 | 43.5811% | **43.8665%** | +0.2854 | [+0.1598, +0.4208] |
| Stanford 2D-3D-S · SPAN8 | 373 | 37.6424% | **46.5591%** | +8.9167 | [+8.3126, +9.4728] |

**Evaluation settings:** Outdoor transfers frozen source weights. Indoor studies supervised cross-scene adaptation with target-scene training and calibration. DensePASS100 is development validation, and its gain interval crosses zero. WildPASS/SynPASS diagnostics informed v3 repairs, so those results are development-time transfer evidence.

<details>
<summary>Expand mAcc, PixelAcc, FWIoU, and mDice (%)</summary>

| Setting | Method | mAcc | PixelAcc | FWIoU | mDice |
|---|---|---:|---:|---:|---:|
| DensePASS13 | Original | 71.59 | 88.86 | 81.05 | 72.76 |
| DensePASS13 | Complete | 72.79 | 88.82 | 81.10 | 73.43 |
| WildPASS8 | Original | 43.56 | 79.91 | 65.31 | 42.31 |
| WildPASS8 | Complete | 70.28 | 81.60 | 69.07 | 68.86 |
| SynPASS22 | Original | 33.82 | 83.03 | 75.38 | 32.37 |
| SynPASS22 | Complete | 34.89 | 80.87 | 73.61 | 33.93 |
| SynPASS13 | Original | 57.22 | 84.98 | 78.63 | 55.91 |
| SynPASS13 | Complete | 57.80 | 84.77 | 78.30 | 56.46 |
| Indoor SPAN8 | Original | 42.98 | 83.17 | 71.98 | 45.90 |
| Indoor SPAN8 | Complete | 52.04 | 86.06 | 76.58 | 56.08 |

mAcc is macro-averaged class recall; PixelAcc is accuracy over valid pixels; FWIoU weights IoU by GT frequency; mDice is macro-averaged class Dice. Dataset metrics use aggregate confusion matrices. Higher mIoU does not imply every metric improves: SynPASS PixelAcc, for example, decreases.

</details>

Sources: [outdoor main table](results/paper20261109/complete_table.json) · [indoor main table](results/indoor_matched20261112/indoor_results.json) · [figure data/source SHA256](docs/assets/readme/figure_data.json)

<a id="indoor"></a>
## 4. Indoor adaptation with the same checkpoint and LoRA

The **Stanford 2D-3D-S SPAN8 preprocessing setup** contains 1,413 panoramas at 1024×512: fit832, calib104, val104, and 373 heldout images from area5. The ordered classes are ceiling, chair, door, floor, sofa, table, wall, and window; 255 is ignored.

| Item | Recorded setting |
|---|---|
| Shared adapted weights | Stage1 `indoor_lora_last.pth` |
| Trainable components | Rank4 SAM2 image-encoder LoRA + 8-class SegFormer decoder |
| Stage1 training | fit832; cross-entropy; ignore_index=255; fixed 1,200 steps |
| Measured training loss | 2.2287 → 0.3426; joint LoRA/decoder training |
| Original inference | Same adapted weights; dense memory; 18 semantic forwards |
| Complete inference | Same adapted weights; I2+I3; 20 semantic forwards; I1 cooperation |
| I1 calibration | Training-area calib104; an additional complete-method calibrator |
| Main result | mIoU 37.6424% → 46.5591%, +8.9167 pp |
| Verification | Equal weight fingerprints; 155,096,619 valid GT pixels per arm; zero out-of-label predictions |

Sharing controls the semantic checkpoint, LoRA, and decoder; additional calibration parameters and supervision are disclosed. The checkpoint follows fixed-step training and is not claimed optimal. Existing evidence does not isolate the training contributions of LoRA and decoder.

![Indoor per-class IoU comparison](results/indoor_matched20261112/figures/indoor_per_class_iou.png)

Table **19.25% → 49.26% IoU** and chair **13.73% → 37.55% IoU** show the largest gains; wall and ceiling also improve. Door, window, and sofa remain weak, particularly sofa at 0.85% IoU.

![Fixed indoor examples: RGB, GT, original, and complete predictions](results/indoor_matched20261112/figures/indoor_fixed_examples.png)

*Fixed heldout indices 0,124,248 were chosen independently of prediction scores. Columns are RGB, GT, original OmniSAM, and complete model.*

<details>
<summary>View measured training loss and all per-class numbers</summary>

![Measured Stage1 training loss](results/indoor_matched20261112/figures/indoor_stage1_training_loss.png)

| Class | Original IoU / % | Complete IoU / % | Difference / pp |
|---|---:|---:|---:|
| ceiling | 83.43 | 88.79 | +5.37 |
| chair | 13.73 | 37.55 | +23.82 |
| door | 5.29 | 9.13 | +3.84 |
| floor | 92.63 | 93.93 | +1.31 |
| sofa | 0.00 | 0.85 | +0.85 |
| table | 19.25 | 49.26 | +30.02 |
| wall | 66.55 | 71.52 | +4.96 |
| window | 20.26 | 21.44 | +1.17 |

</details>

Protocol/evidence: [configuration](configs/piers/INDOOR_Matched_Fold1.yaml) · [completion checks](results/indoor_matched20261112/FINAL_VERIFICATION.json) · [split/provenance](results/indoor_matched20261112/provenance_check.json) · [indoor reproduction](REPRODUCE_INDOOR.md)

<a id="controls"></a>
## 5. Configuration controls and efficiency

### Completed combinations

| Configuration | DensePASS100 mIoU / % | Indoor373 mIoU / % |
|---|---:|---:|
| Original OmniSAM | 60.2961 | 37.6424 |
| I2-only, B=0 | 60.1447 | — |
| I2 + I3, B=2 | 60.5018 | 42.0019 |
| Complete I1 + I2 + I3 | 60.8555 | 46.5591 |

Indoors, I2+I3 improves over original by **+4.3595 pp**, and adding I1 adds **+4.5572 pp**. These are measured combination differences, not independent indoor attributions for I2 and I3. “—” denotes an unmeasured main-table configuration.

A separate **full-system I2 toggle** on DensePASS obtains 60.9218% without I2 and 60.8555% with I2: −0.0663 pp, 95% CI [−0.5544, +0.3502]. Three fixed images give small-sample mean system time 13.457 → 13.382 seconds, about 0.56% lower, without established VRAM savings.

Sources: [combination accuracy](results/paper20261109/memory_component_accuracy.json) · [full-system I2 toggle](results/paper20261109/full_I2_toggle.json) · [historical I3 controls](docs/piers/INNOV3_成果文档_接缝按需补看.md)

### Recorded complete-system cost

These serial means use **3 fixed images × 2 measured repeats per image** for each setting on RTX6000D. Initial weight loading is excluded; genuine text inference, IPC, and output writing are included.

| Outdoor setting | Original · s/image | Complete · s/image |
|---|---:|---:|
| DensePASS13 | 4.603 | 13.009 |
| WildPASS8 | 4.205 | 16.094 |
| SynPASS22 | 4.358 | 19.472 |
| SynPASS13 | 4.069 | 12.513 |

Recorded whole-device peak usage is approximately 6,457 MiB for original and 9,522 MiB for complete. Additional computation buys accuracy and category coverage; **a whole-system speed or VRAM advantage over original is not established**. Indoor timings sum selected compute stages and cannot be directly compared to this table. Web time additionally includes loading and transfer.

Sources: [DensePASS efficiency](results/paper20261109/densepass_efficiency.json) · [other outdoor efficiency](results/paper20261109/native_efficiency.json) · [efficiency handoff](docs/piers/CURSOR_EFFICIENCY_HANDOFF_20261111.md)

<a id="web"></a>
## 6. Web workbench and real inference

The workbench combines a **local FastAPI interface, an SSH tunnel, and a GPU inference service**. The local machine does not need GPU PyTorch; the server must have the models and weights.

![Real indoor complete-model inference in the web workbench](results/indoor_matched20261112/web/workbench.jpg)

*This is a real job in the Chinese-language interface. Its accuracy is a single-image score, separate from the 373-image aggregate.*

- **Scenes/queries:** Outdoor and indoor; blank text uses defaults, or request categories and supported Chinese aliases.
- **Inspection:** RGB, semantic, instance, sliding comparison, opacity, zoom/pan, and class/instance highlighting.
- **Scoring/export:** User-supplied GT enables image metrics. GT is scored locally, never sent to the model. Export class IDs, 16-bit instance IDs, overlays, JSON audits, and ZIP bundles.
- **Task management:** History, stage progress, GPU exclusion, idle unloading, and manual release.
- **Real acceptance:** Three fixed indoor web predictions match formal predictions pixel-for-pixel; nine result screenshots and one experiment-dashboard screenshot are archived.

Indoor SPAN8 defaults/subsets use the adapted complete model. Requests containing other indoor classes use a separately labelled generic text route. Associated instance counts are model estimates; instance AP has not been benchmarked.

See [web deployment](apps/panorama_web/README.md) · [acceptance record](docs/piers/INDOOR_WEB_RELEASE_20261112.md) · [pixel-equivalence checks](results/indoor_matched20261112/web/verification.json).

<a id="start"></a>
## 7. Quick start

### Verify archived results on CPU

```bash
git clone https://github.com/21Liujj/piers.git
cd piers
python -m pip install numpy pillow
python scripts/paper/reproduce.py verify-ledgers
python scripts/piers/verify_indoor_results.py
```

The outdoor command reconstructs four settings. Indoor verifies five aggregate metrics, per-class IoU, source/calibrator fingerprints for 373 images and three configurations. These commands read ledgers; they start no training or new inference.

### GPU inference environment

The recorded environment is Linux x86_64, Python 3.12, PyTorch 2.8.0+cu128, transformers 4.57.6, and RTX6000D; see [requirements](requirements-paper-20261109.txt). Other platforms need an appropriate PyTorch/CUDA stack.

```bash
python -m pip install -r requirements-paper-20261109.txt
python -m pip install -e . --no-deps
python scripts/paper/reproduce.py fetch-assets
```

Use the [outdoor guide](REPRODUCE.md) for datasets, manifests, and paired inference. Use the [indoor guide](REPRODUCE_INDOOR.md) for Stage1 weights, protocol, and calibrators. Indoor retains original server-path requirements; arrange directories first. Two SAM2 backends use separate processes to avoid namespace conflicts.

### Local Windows workbench

```powershell
python -m venv .venv-web
.\.venv-web\Scripts\python.exe -m pip install -r apps/panorama_web/requirements.txt
.\.venv-web\Scripts\python.exe apps/panorama_web/app.py --port 8010
```

Open [http://127.0.0.1:8010](http://127.0.0.1:8010) and configure the GPU server. Passwords remain in process memory; do not commit passwords, tokens, or personal connection settings. Full prerequisites are in the [workbench README](apps/panorama_web/README.md).

<a id="artifacts"></a>
## 8. Repository and downloads

```text
apps/panorama_web/                Local interface, SSH transport, GPU service
src/piers_ljj/                    Geometry, text, cooperation, memory, seams
scripts/paper/                   Outdoor reproduction, checks, README figures
scripts/piers/                   Indoor training, matched inference, calibration, scoring
experiments/paper20261109/        Frozen outdoor runtime
configs/piers/                   Dataset protocols, experiment matrix, task settings
results/paper20261109/            Outdoor tables, integer ledgers, efficiency evidence
results/indoor_matched20261112/   Indoor tables, splits, calibrators, figures, web checks
assets/                          Weight indexes and small calibrators
docs/                           Method records, acceptance notes, README figures
tests/                          Protocol, geometry, fusion, and other tests
```

| Resource | Contents |
|---|---|
| [Indoor/web v0.4](https://github.com/21Liujj/piers/releases/tag/v0.4-indoor-20261112) | 186 MB shared weights, per-image evidence, web examples, screenshots |
| [Frozen outdoor v0.3](https://github.com/21Liujj/piers/releases/tag/v0.3-paper-20261109) | Outdoor inference weights and reproduction resources |
| [Indoor asset index](assets/indoor20261112/release_assets.json) | Sizes, download URLs, SHA256 values |
| [Outdoor weight index](assets/paper20261109/weights.json) | Required weights and checksums |
| [Chinese experiment/results draft](docs/piers/experiments/INDOOR-MATCHED-DINO-20261112/RESULTS_AND_THESIS_DRAFT.txt) | Indoor methods, analysis, scope, and reproduction |

Code and compact evidence are in Git; large weights and prediction bundles are Release assets. Obtain original datasets from their sources. The web bundle includes only three fixed demonstration examples.

<a id="evidence"></a>
## 9. Reproducibility, scope, and acknowledgments

**Archived evidence:** Exact input manifests/hashes, integer per-image confusion matrices, checkpoint/LoRA fingerprints, calibrators, training logs, original experimental source, and environments. [Publication checks](results/indoor_matched20261112/publication_validation.json) include 18 web CPU contracts, 4 indoor protocol tests, and fresh-checkout verification. New README charts read archived JSON directly; rebuild them with `python scripts/paper/readme_figures.py` after installing plotting dependencies.

Interpretation and reuse should retain these boundaries:

1. **Different training settings:** Outdoor frozen transfer and indoor supervised adaptation answer distinct questions. Semantic weights are shared within each pair; outdoor/indoor weights need not be byte-identical.
2. **Limited test independence:** DensePASS was used for development; outdoor target diagnostics informed repairs. Indoor has one fold/seed, unverified fit/calib room isolation, and earlier heldout smoke inspection. Image bootstrap does not remove same-room view correlation.
3. **Bounded module evidence:** Combination gains do not replace independent ablations; registered configurations are not all completed measurements. Historical CLIP, six-arm, and different-budget runs retain their own protocols and must not be mixed into the main table.
4. **Remaining gaps:** Door/window/sofa accuracy is limited; LoRA is not proven optimal. Whole-system acceleration, VRAM savings, and final Jetson performance remain unestablished.
5. **Demo/evaluation scopes differ:** Image scores, estimated instances, and interactive time do not replace full-dataset semantic metrics, instance AP, or isolated end-to-end benchmarks.

This project builds on OmniSAM in [effective_omnisam](third_party/effective_omnisam/), uses [Grounded-SAM2-related code](third_party/grounded_sam2/), Grounding DINO, and SAM2, and acknowledges their authors and the DensePASS, WildPASS, SynPASS, and Stanford 2D-3D-S dataset authors. Consult respective sources/licenses for third-party code, models, and data; this repository does not relicense them.
