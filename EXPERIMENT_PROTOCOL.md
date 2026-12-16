# Experiment Protocol

This protocol defines the scientific methodology for training, validation, evaluation, and comparison of small-object detectors on IRDST-real.

The finalized E01 Full Training policy is in [§23](#23-e01-full-training-protocol-2026-11-29). The supplementary YOLO26n-P2 baseline is governed by [§24](#24-e02-supplementary-yolo26n-p2-baseline-2026-11-30). Earlier settings document the applicable historical stages. The E01 operations specification defines its launch prerequisites.

| Status | Meaning |
|---|---|
| Mandatory | Applies to all relevant experiments. Document and justify deviations explicitly. |
| Initial default | Starting configuration. Record and justify changes before the corresponding run. |
| Optional | Candidate for a documented experiment when resources permit. |
| Open | Requires a documented decision before the applicable experiment begins. |

## 1. Research Objectives

The research topic is **Small Object Detection in Infrared Images**. The primary comparison uses single-channel normalized infrared input (E01) and three architectures trained from scratch.

1. Compare architecture and loss choices on object localization, segmentation quality, and generalization.
2. Quantify compute, latency, memory, and calibration at common false-alarm budgets.
3. Analyze target size, contrast, background, localization errors, and failure cases. Use explainability to characterize the evidence each model uses.
4. Use the primary comparison to decide whether to add one or two controlled transfer-learning or fine-tuning configurations.

## 2. Candidate Architectures

| Architecture | Role | Status |
|---|---|---|
| U-Net | Classical CNN segmentation baseline | Primary, from scratch |
| DNANet | Specialized infrared small target segmentation | Primary, from scratch, Pilot exception |
| SegFormer-B0 | Transformer-based semantic segmentation | Primary, from scratch, Pilot exception |
| YOLO26n-P2 (Y02), native initialization | Supplementary single-class bounding-box baseline | E02, from scratch, local feasibility verified, scientific run requires separate authorization |
| YOLO26n (Y01) and YOLO26n-P2 with modified P2 bias | Historical bounding-box investigations | Archived |

From-scratch runs initialize all trainable weights without a pretrained checkpoint. Transfer-learning runs initialize some or all weights from a pretrained checkpoint and record its source, pretrained layers, input-channel adaptation, freezing schedule, and fine-tuning policy. Treat initialization strategy as an experimental factor when comparing architectures.

## 3. Dataset Protocol

irdst_real_splits.csv is the authoritative source of split membership. Finalized splits require explicit approval to regenerate or modify.

| Split | Images | Targets | Authorized use |
|---|---:|---:|---|
| Train | 27038 | 27832 | Parameter optimization |
| Validation | 4772 | 4912 | Historical development pool and parent of the four frozen E01 roles in §23 |
| Official Test | 8130 | 8341 | Final evaluation after configuration freeze |
| Clean Test | 7954 | 8165 | Final evaluation after configuration freeze |

Clean Test is a subset of Official Test. Report results for both splits and interpret them as dependent estimates. The retained development pool has unique decoded-pixel hashes and shares none with Official Test. Scene-level independence remains unconfirmed, and residual near-duplicate relationships limit the interpretation of test results.

Binary masks are canonical annotations. Derive object instances from 8-connected foreground components, and derive each detection ground-truth box as the tight axis-aligned box around one component. In pixel-center coordinates where the first pixel center is `(0, 0)`, place box edges half a pixel outside the outermost component pixel centers. This gives a single-pixel object a 1 × 1 box.

## 4. Baseline Preprocessing

| Setting | Initial default |
|---|---|
| Source and dtype | Original infrared image as float32 |
| Normalization | Intensity $I/255$ |
| Channels | Single-channel IR, or IR repeated three times when required by the architecture |
| Spatial resolution | Original resolution |
| Padding | Right and bottom padding to dimensions divisible by 32 |
| Valid region | Mask original pixels for segmentation loss and evaluation |
| Resizing | No downscaling |
| Train augmentation | Horizontal flip with probability 0.5, applied jointly to inputs and annotations |
| Validation and Test | Deterministic preprocessing |
| Execution | On the fly |

Use E01 with one channel for the primary comparison. Document architecture-specific normalization for any future pretrained configuration. The historical Local Contrast and SVD Residual formulations remain in [02_Preprocessing.ipynb](notebooks/02_Preprocessing.ipynb).

Tiling is optional. Dimensions below are in pixels.

| Tile size | Overlap | Stride |
|---:|---:|---:|
| 256 | 64 | 192 |
| 384 | 96 | 288 |
| 512 | 128 | 384 |

Document border handling and the overlap merge rule. Reconstruct segmentation predictions or map and merge detections in original-image coordinates before evaluation. Evaluate each canonical ground-truth target once per image, including targets covered by multiple tiles.

## 5. Initial U-Net Training Configuration

| Parameter | Initial value |
|---|---|
| Framework | PyTorch |
| Input channels | 1 |
| Output channels | 1 |
| Initialization | From scratch |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Maximum epochs | 50 |
| Early stopping patience | 10 |
| Scheduler | ReduceLROnPlateau |
| Physical batch size | Initially 1–2, subject to GPU profiling |
| Gradient accumulation | If needed |
| Mixed precision | FP16 when supported |
| Random seed | 2026 |
| Checkpoint selection | Maximum Validation Object F1 at 3 px |

Use valid-region-aware batch padding for variable image dimensions or document another compatible batching strategy. Include batch-added padding in the valid-region mask. Gradient accumulation combines gradients across forward passes. BatchNorm statistics still use the physical batch from each forward pass.

Set the initial early stopping counter to the number of consecutive validation epochs without a strict Object F1 improvement. Choose and record the scheduler monitor, mode, and settings before training. Record physical batch size, accumulation steps, and precision. Justify architecture-specific changes to these U-Net defaults.

## 6. Loss Functions

The initial segmentation loss is $L_{\mathrm{total}} = 0.5L_{\mathrm{BCE}} + 0.5L_{\mathrm{Dice}}$. For a batch of $B$ images, let $V_i$ be the set of valid pixels of image $i$, $z_{ij}$ the logit at pixel $j$, $p_{ij}=\sigma(z_{ij})$, and $y_{ij}\in\{0,1\}$ the mask label.

$$
L_{\mathrm{BCE}} =
\frac{\sum_{i=1}^{B}\sum_{j\in V_i}\operatorname{BCEWithLogits}(z_{ij}, y_{ij})}
{\sum_{i=1}^{B}|V_i|},
\qquad
L_{\mathrm{Dice}} =
\frac{1}{B}\sum_{i=1}^{B}\left(
1-\frac{2\sum_{j\in V_i}p_{ij}y_{ij}+\epsilon}
{\sum_{j\in V_i} p_{ij}+\sum_{j\in V_i}y_{ij}+\epsilon}
\right).
$$

Use unreduced, numerically stable `BCEWithLogitsLoss` on logits and reduce only valid pixels. Average soft Dice loss equally across images with $\epsilon=10^{-6}$. Each image must contain at least one valid pixel. For an empty foreground mask, the Dice loss is $1-\epsilon/(\sum_{j\in V_i}p_{ij}+\epsilon)$, which is zero for zero predicted foreground mass and increases with predicted mass. Under mixed precision, compute the loss reductions and the sigmoid used for Dice in float32.

Optional segmentation alternatives are Weighted BCE, Dice Loss alone, Focal Loss, Tversky Loss, Soft IoU Loss, and Scale and Location Sensitive Loss. Object detectors may use their native losses. Record the selected loss, terms, weights, and reduction.

## 7. Evaluation Metrics

Compute each metric separately for each split. Define $R(a,b)=a/b$ for $b>0$ and $R(a,0)=0$. The nIoU and localization conventions below apply explicitly.

### Pixel-level metrics

Let $TP_p$, $FP_p$, and $FN_p$ be pixel counts summed across all valid pixels of the split. Let $N_p$ be the total number of valid pixels, including background, and $N$ the image count.

| Metric | Definition |
|---|---|
| Global foreground IoU | $R(TP_p, TP_p+FP_p+FN_p)$ |
| nIoU | $N^{-1}\sum_i \mathrm{IoU}_i$, with equal weight per image |
| Dice / Pixel F1 | $R(2TP_p, 2TP_p+FP_p+FN_p)$ |
| Pixel Precision | $R(TP_p, TP_p+FP_p)$ |
| Pixel Recall | $R(TP_p, TP_p+FN_p)$ |
| Pixel False Alarm Rate (Fa) | $R(FP_p, N_p)$ |

For nIoU, $\mathrm{IoU}_i$ is foreground intersection divided by foreground union. Assign $\mathrm{IoU}_i=1$ when both masks are empty and $0$ when exactly one is empty. A split with both masks empty throughout has global IoU, Dice, Precision, and Recall of zero by the stated ratio convention. Fa counts false-positive pixels per valid image pixel.

### Object-level metrics

Use the common matching protocol in §8. Let $TP_o$, $FP_o$, and $FN_o$ be object counts summed across images. Let $d_k$ be the center distance of match $k$ in original-image pixels.

| Metric | Definition |
|---|---|
| Probability of Detection (Pd) | $R(TP_o, TP_o+FN_o)$ |
| Object Precision | $R(TP_o, TP_o+FP_o)$ |
| Object F1 | $R(2TP_o, 2TP_o+FP_o+FN_o)$ |
| False Positives per Image (FPPI) | $R(FP_o, N)$ |
| Mean Localization Error | $(\sum_{k=1}^{TP_o}d_k)/TP_o$ for $TP_o>0$, otherwise N/A |
| FROC | Operating points $(\mathrm{FPPI}(t),\mathrm{Pd}(t))$ over documented thresholds $t$ |

**Primary metric:** Object F1 at a localization tolerance of 3 px. FPPI counts unmatched predicted objects per image and includes images without targets. For FROC, sweep detector confidence or segmentation probability and recompute the predictions and matches at each threshold. Record the threshold grid and tolerance. Show measured operating points.

### Bounding box metrics

These additional metrics apply to detectors and optionally to boxes derived from segmentation masks. Box IoU is $R(|B_p\cap B_g|, |B_p\cup B_g|)$ using continuous box areas for prediction $B_p$ and ground truth $B_g$. Keep box IoU and pixel IoU in separate comparisons.

At an IoU threshold $u$, order predictions across the split by decreasing confidence with deterministic ties. Match each prediction to the highest-IoU unmatched ground-truth box in its image if IoU is at least $u$, resolving ties by stable ground-truth order. Assign remaining predictions as false positives and remaining targets as false negatives. Use these counts for Box Precision $R(TP_b, TP_b+FP_b)$ and Box Recall $R(TP_b, TP_b+FN_b)$ at the frozen operating threshold and $u=0.50$ by default. For AP, use the scored predictions retained by the documented inference and postprocessing configuration before the operating threshold is applied. Keep score floors and per-image caps fixed and report them.

For the ranked list at IoU threshold $u$, let $P_k$ and $R_k$ be cumulative box precision and recall at rank $k$. Define $P_{\mathrm{interp}}(r)=\max_{k:R_k\ge r}P_k$, with zero for an empty set, and

$$
\mathrm{AP}(u) = \frac{1}{101}\sum_{j=0}^{100}P_{\mathrm{interp}}(j/100).
$$

AP@0.5 is $\mathrm{AP}(0.50)$. AP@0.5:0.95 is the arithmetic mean over $u\in\{0.50,0.55,\ldots,0.95\}$. Report AP as N/A for a split without ground-truth boxes. A split with ground truth and zero predictions has AP of zero. mAP averages AP across classes, so on this single-class dataset it equals AP for the same IoU setting.

## 8. Common Object Matching Protocol

Evaluate in original-image pixel coordinates after cropping padding and undoing any coordinate transforms. Use a common pixel-center convention for masks and boxes.

| Source | Object extraction | Center and confidence |
|---|---|---|
| Segmentation | Apply sigmoid to logits, apply the selected probability threshold inclusively ($p\ge t$) on the reconstructed valid probability map, and extract 8-connected foreground components, including single pixels | Arithmetic mean of the component pixel centers. Initial confidence is the maximum probability within the component. |
| Detection | Apply documented architecture-specific postprocessing and the inclusive confidence threshold | Bounding box center and detector confidence |
| Ground truth | Extract 8-connected canonical mask components | Arithmetic mean of the component pixel centers |

Within each image, compute Euclidean center distance $d(p,g)=\sqrt{(x_p-x_g)^2+(y_p-y_g)^2}$. Form eligible pairs only where $d\le\tau$, with $\tau=3$ px for the primary evaluation and $\tau\in\{1,5\}$ px for sensitivity analysis at the same frozen operating point.

Use deterministic one-to-one matching. First maximize the number of eligible matches, then minimize their total distance. Resolve exact ties by a fixed order of predictions and targets. Use mask component order by first pixel in row-major order and a documented stable detector output order. Among equally optimal match sets, choose the lexicographically first ordered list of prediction and target index pairs. Each match contributes one TP, each unmatched prediction one FP, and each unmatched target one FN. Duplicate detections of a target can account for at most one successful match. Report distances for matched targets and summarize them using §7. Centroid matching measures localization. Pixel and box metrics measure segmentation overlap and box geometry, respectively.

## 9. Checkpoint and Threshold Selection

1. For segmentation, evaluate checkpoints at a fixed probability threshold of 0.5 and select the checkpoint with maximum Validation Object F1 at 3 px. Keep the earliest checkpoint when scores tie.
2. For the selected checkpoint, sweep Validation thresholds $0.05, 0.10, \ldots, 0.95$. Maximize Object F1 at 3 px. Break ties by lower FPPI, then by lower threshold if both scores are equal.
3. For detectors, declare a fixed checkpoint-selection confidence threshold and confidence sweep before training. Use the same grid and a checkpoint threshold of 0.5 by default when scores support that range. Use Validation Object F1 at 3 px and the same tie rules. Record NMS type, NMS IoU threshold, score floors, detection caps, and other postprocessing settings. Select any tuned settings using Validation only.
4. Freeze the checkpoint, threshold, preprocessing, and postprocessing before evaluating Official Test or Clean Test. Test results must never inform model parameters, thresholds, or other configuration choices.

Pilot used this checkpoint-selection rule and the parallel per-epoch analysis in §21. E01 Full Training follows §23 for checkpoint selection, calibration and release of evaluation splits.

## 10. Training Stages

| Stage | Data and duration | Required checks or outcome |
|---|---|---|
| Smoke test | 2–8 Train images | Verify forward and backward passes, tensor shapes, gradient stability, loss behavior, GPU compatibility, and metric correctness using simple expected cases. |
| Overfit test | 8–16 Train images | Disable augmentation and verify that the model can fit the subset. |
| Pilot training | Frozen 512 Train and 128 Validation images, four initial epochs | Use the fixed six-run matrix in §21. Complete all four epochs and record threshold sensitivity, runtime, and peak VRAM. |
| Full training | Full Train and Full Epoch Selection for E01 | Fit on Full Train and select the checkpoint on Full Epoch Selection under §23. Full Training requires explicit launch approval. |
| Final evaluation | Official Test and Clean Test | Evaluate the frozen candidate roster and report both results under §23. |

## 11. Historical Input Representations

| Experiment | Input representation |
|---|---|
| E01 | IR |
| E02 | IR + IR + IR |
| E03 | IR + Local Contrast + IR |
| E04 | IR + IR + SVD Residual |
| E05 | IR + Local Contrast + SVD Residual |

E01 is the active input representation. E02 was the channel-count control in the earlier representation study design. E02–E05, including SVD and Local Contrast ablations, have been retired from the active research plan. The preprocessing code and completed historical findings are retained.

## 12. Target-Level Performance Analysis

Measure target area as the pixel count of its canonical mask component. Use these initial area bins.

| Area (px) | Category |
|---:|---|
| 1–4 | 1–4 px |
| 5–8 | 5–8 px |
| 9–16 | 9–16 px |
| ≥17 | ≥17 px |

Additional dimensions are signal-to-clutter ratio (SCR), local contrast, original image resolution, number of targets per image, and distance from image boundaries. Specify the SCR and local contrast formulas, the background neighborhood and valid sampling rules, and the boundary-distance convention before subgroup analysis. Define data-dependent category boundaries using Train only and freeze them before final testing. Document bin edges, how missing measurements are handled, and any background categories used.

Run matching on each full image at the frozen operating point before assigning ground-truth targets to groups. For group $c$, report its total canonical target count $N_c$, matched count $M_c$, and $\mathrm{Pd}_c=M_c/N_c$ when $N_c>0$. Report N/A when $N_c=0$.

## 13. Computational Efficiency

| Metric | Measurement convention |
|---|---|
| Number of parameters | Report total parameters and, when applicable, trainable parameters. |
| Computational complexity | GFLOPs per forward pass at stated input dimensions and batch size. Record the counting method, including the multiply–accumulate convention. |
| Checkpoint size | Report file size and checkpoint contents. |
| Inference latency | Report elapsed time per image and the timing statistic and sample count. |
| Throughput | FPS as processed images divided by timed seconds. Count reconstructed full images for tiled inference. |
| Peak training VRAM | Report peak GPU memory over representative training steps, with measurement scope and tooling. |
| Peak inference VRAM | Report peak GPU memory over representative inference, with measurement scope and tooling. |
| Training time | Report elapsed time and state which stages, including validation, are timed. |
| Data preprocessing time | Report wall time and whether features are computed on the fly or read from a cache. |

Document hardware, precision, original and model input resolutions, padding or tiling, and physical batch size. Use warm-up and GPU synchronization at timed boundaries where applicable. Time model-only inference from prepared device inputs through the forward pass. Time end-to-end inference over the documented input-to-prediction path, including preprocessing, transfers, and postprocessing, and record whether file I/O is included. Compare runs under matched measurement conditions.

## 14. Reproducibility and Experiment Tracking

Use 2026 as the primary research seed. Record random number generator and data-loading seed settings, subset selection, and relevant determinism settings. Label runs as exploratory, pilot, or final. For each run, record the following.

- Model architecture, configuration, and initialization.
- Dataset manifest version or checksum and subset IDs or selection rules, if applicable.
- Preprocessing configuration and training hyperparameters.
- Seeds, software versions, and hardware configuration.
- Checkpoint selection criterion, selected checkpoint and thresholds, and postprocessing settings.
- Training history, evaluation results by split, runtime, and memory statistics.

Optional independent repeats for selected final configurations use additional recorded seeds when resources permit. Report the run count, mean, and standard deviation for completed repeats. A single run supports only a single-run estimate.

## 15. Explainability and Qualitative Analysis

Plan Grad-CAM where suitable, architecture-specific explainability methods, and inspection of intermediate feature maps. Record the layer and prediction being visualized. Show successful detections, false positives, false negatives, localization errors, and examples with challenging infrared backgrounds. Use a documented example-selection rule and retain the source image IDs and operating point. Treat visualizations as qualitative supporting evidence about model behavior.

## 16. Known Methodological Limitations

- Scene-level independence remains unconfirmed. Residual near-duplicate relationships limit claims about leakage and generalization.
- Annotation inconsistencies can affect both pixel-level scores and target counts.
- Small pixel displacements can substantially change overlap metrics for tiny targets.
- Connected components are a proxy for object instances. Touching targets may merge and fragmented masks may split one target.
- Hardware and compute constraints may limit batch size, architecture coverage, or repeated training.
- Limited repeats, when applicable, constrain conclusions about run-to-run variability.
- Differences between pretrained and from-scratch models can affect architecture comparisons.

## 17. Protocol Maintenance

| Status | Application |
|---|---|
| Mandatory | Frozen split membership, Validation-only selection, final-only test evaluation, canonical annotations, common object matching, and documented deviations |
| Initial default | U-Net recipe, original-resolution preprocessing, baseline loss, and selection defaults |
| Optional | Planned architecture experiments, tiling, ablations, alternative losses, caching, and repeated runs |
| Open | YOLO version, transfer-learning configurations, GPU-dependent batch and precision settings, scheduler details, detector postprocessing, and subgroup measurement definitions |

Document protocol changes explicitly with the date, rationale, affected experiments, and impact on comparability. Record and justify run-specific deviations. Preserve the protocol version used by completed runs and document any amendment motivated by individual experimental results. Keep finalized test results out of configuration selection.

## 18. Repository Integration

Consult the relevant protocol sections before implementation.

## 19. Visualization and Reporting

### Per-run artifacts

Keep implementation checks in `outputs/<model>/implementation/`. Write experimental artifacts to `outputs/<model>/<experiment>/<run_id>/`, with `validation/`, `official_test/`, and `clean_test/` subdirectories for evaluation. Use a unique run ID for each architecture variant, input representation, seed, and training configuration. YOLO uses distinct `Y01/` and `Y02/` experiment directories. Display figures in the notebooks and export PNGs at 160 dpi. Use snake-case basenames and export reporting tables as CSV and JSON. Record the trained checkpoint ID, split, score grid, tolerances, and frozen operating point. Sections without source artifacts skip; implementation fixtures never enter experiment directories.

### Learning curves

Provide `history.csv` with one row per completed epoch. Use `epoch` (1-based), `learning_rate` (effective rate for the recorded epoch), `train_loss`, `val_loss`, paired `train_*` and `val_*` native loss components, and `val_object_f1`, `val_pd`, `val_object_precision`, and `val_fppi` at the fixed checkpoint threshold and 3 px. The notebooks expose the full column contract as `history_contract`. Put optional `best_checkpoint_epoch` and `early_stopping_epoch` in `history_metadata.json`. Record `training_time_s` when measured.

Segmentation records BCE and Dice loss and Validation pixel IoU, nIoU, Dice, foreground precision and recall, and pixel Fa. Preserve DNANet auxiliary and fused loss terms where available. YOLO records box, classification, and L1 loss, both native detection branches where available, and Validation Box Precision, Box Recall, AP@0.5 and AP@0.5:0.95. The metric columns on each row describe the same checkpoint and Validation subset.

### Evaluation and qualitative analysis

- Report object TP, FP, FN, ground-truth and prediction counts, Object Precision, Pd, Object F1, FPPI and mean localization error at 1, 3 and 5 px. Include measured object PR and FROC points at 3 px and threshold panels for Object F1, Pd, Object Precision and FPPI. Segmentation components can split or merge over the sweep, so object PR points are shown in threshold order.
- For segmentation, report Background and Foreground precision, recall, F1 and support, macro and weighted averages, both pixel confusion matrices and the pixel metrics from §7. Exclude padding. Optional pixel PR uses streaming counts in 1,024 uniform probability bins and trapezoidal PR-AUC from occupied bins with the starting point (recall 0, precision 1). Pixel PR-AUC is approximate and undefined without foreground pixels. For YOLO, report box counts and metrics, ranked box PR at IoU 0.50, 0.75 and 0.95, and AP at all §7 IoUs. Use object TP/FP/FN plots for the detector.
- Save the selected point in `operating_point.json` under the applicable selection policy. For E01 Full, only Full Calibration supplies final operating points and both test reports use the frozen points in §23. Keep object, pixel and box curves and labels separate.
- Show original-resolution IR with a target-centered detail. Segmentation panels show the canonical mask, probability, binary mask, overlay and TP/FP/FN errors. YOLO panels show boxes, scores, canonical and predicted centers, matched distances and unmatched detections. Use green for TP, orange for FP and magenta for FN. Select the lexicographically first record ID in each available category of complete detection, any false positive and any missed target. Zoom on the first missed target for a miss, a matched target or first canonical target for false-positive cases, or the first false positive for a target-free frame.
- Include the §12 area groups and separate counts for 1 px and 2–4 px, Pd vs. SCR and local contrast, localization distances, and false positives by frame and confidence. SCR and contrast use the 01_EDA target mean minus local background mean, with SCR dividing by the background standard deviation floored at 1/255. The rectangular background extends the target box by the greater of 6 px or twice its longest side and excludes other foreground and the target box. Use cached geometry-checked target measurements or equivalent per-component values. Derive quartile edges from finite cached EDA values belonging to the finalized Train split and record the edges and source. Report missing measurements and each group's ground-truth count. Subgroup metrics use matches from the full image at the frozen point.

### Reporting inputs

- Set the notebook run ID and provide `evaluation_inputs[split]` for segmentation or `evaluation_inputs[experiment][split]` for YOLO. Each entry requires a trained `checkpoint_id` and a `frames` callable yielding deterministic scored records from that checkpoint, with an optional `frozen` Validation operating point. A record always includes `image_id`. Use the original-image pixels and split manifest. Segmentation records also include aligned 2-D `probability`, `target`, `valid_mask`, `original_shape`, and optional `flipped`. Supply the evaluated head's probabilities after sigmoid and any full-image reconstruction. The segmentation callable must replay the same records for target analysis. YOLO records use manifest order, with `prediction` from the reviewed postprocessing before the operating threshold and a `target` mapping containing canonical `boxes`, `centers`, and mask-component `areas`. A record can supply optional `characteristics` keyed by the 1-based canonical component index, with `scr` and `local_contrast` values from the EDA definitions.
- Supply measured values in `efficiency_measurements.json` by metric name with `value` and `conditions`, or a list of these records for multiple measurement scopes. Use the notebook's supported metric names and §13 conditions, including the GFLOP counting method and MAC convention, checkpoint contents, timing and memory scope, hardware, precision, shapes, warm-up and sample count where applicable. Keep model-only and end-to-end inference separate. Report peak allocated and reserved GPU memory for each measured phase. Parameter counts come from implementation validation.

## 20. Notebook Training Defaults (2026-11-26)

This section records the historical notebook defaults. For E01 Full, §23 supersedes the validation roles, checkpoint ranking, scheduler monitor, stopping policy and operating-point selection. The E01 operations specification supersedes the epoch-only persistence and resume design for Full.

These initial settings establish a from-scratch comparison at the unchanged original resolution. Reassess learning rates, memory needs and stopping behavior with authorized Train/Validation experiments. SegFormer starts at a lower learning rate for the transformer encoder. The two YOLO variants share the optimizer and retain the pinned native criterion, gains, STAL assignments, and no-NMS end-to-end postprocessing.

| Model | Optimizer | Learning rate | Weight decay |
|---|---|---:|---:|
| U-Net | AdamW | 0.001 | 0.0001 |
| DNANet | AdamW | 0.001 | 0.0001 |
| SegFormer-B0 | AdamW | 0.0003 | 0.0001 |
| YOLO26n Y01 and YOLO26n-P2 Y02 | AdamW | 0.001 | 0.0005 |

AdamW uses betas (0.9, 0.999), epsilon 1e-8 and one parameter group. All models use ReduceLROnPlateau on fixed-threshold Validation Object F1@3 px, maximize, factor 0.5, patience 3, absolute threshold 0, cooldown 0 and minimum LR 1e-6. The scheduler takes one observation per completed epoch. History records the LR used and the next LR. The independent early stopping counter stops at 10 consecutive epochs without strict improvement, with a limit of 50 epochs for Full. The first tied score keeps the earlier checkpoint. Three consecutive zero scores at the fixed threshold trigger a diagnostic. Overfit uses the same control flow with explicitly labeled Train-subset evaluation.

Begin at physical batch 1, accumulation 4, and CUDA FP16 with GradScaler (initial scale 128). FP32 is an explicit run setting. A nonfinite loss aborts the epoch. FP16 overflow skips the update and reduces scaling. Nonfinite FP32 gradients abort. Each window uses its actual counts, including the final short window. Segmentation weights native microbatch BCE by valid pixels and native Dice by images before applying the original 0.5/0.5 gains. DNANet uses this reduction for all four supervision heads and evaluates the fused head. YOLO sums native batch-scaled losses and divides by window image count. Its STAL assignment and target-score normalization remain local to each physical batch, so accumulation can differ from a larger physical batch. Architecture operations, including BatchNorm and batch padding, still see physical batches. Epoch logs use the same denominators over the epoch. YOLO logs raw branches and progressive-weighted combined terms, validates with the current epoch's weights, and calls the native progressive update once for the next epoch.

| Stage | Train | Scored split | Epoch limit | Augmentation |
|---|---:|---|---:|---|
| Implementation | Existing validation probes | Existing fixtures and sample checks | 0 | Controlled checks |
| Smoke | 4 | 4 Validation | 1 | Baseline flip |
| Overfit | 12 | Same 12 Train images, explicitly labeled | 50 | Disabled |
| Pilot | 512 | 128 Validation | 4 | Baseline flip |

Subsets use a seeded sample of manifest positions and preserve manifest order for scoring. Train shuffle and flip use a deterministic seed derived from the run seed and epoch. Smoke can explicitly prioritize the maximum padded area, height and width in each split for a future memory check. These probes retain original resolution. Windows defaults to zero workers for notebook-defined datasets. Colab can optionally use forked CPU workers. Full runs require an authorization field matching the run ID in addition to the training switch. Exploratory artifacts use a stage directory and Overfit does not freeze a Validation threshold.

Each scoring epoch uses one forward pass per batch at the checkpoint threshold. The final Validation sweep streams segmentation maps or reuses retained YOLO detections, then freezes the chosen threshold and its metrics. Segmentation makes one further streaming pass for the per-target and qualitative analysis at that threshold.

Each run has independent output and checkpoint directories. Full uses `<root>/<model>/<experiment>/<run_id>` and exploratory stages use `<root>/<model>/<stage>/<experiment>/<run_id>`. `last.pt` is the epoch-boundary transaction and `best.pt` identifies the first maximum at threshold 0.5. The versioned checkpoint stores model, optimizer, scheduler, scaler, epoch and step counters, best and stopping state, committed history, training configuration, manifest digest, runtime, RNG and epoch sampling state, and YOLO progressive state. Writes use read-verified temporary files in the destination directory and atomic replacement. A pending best can be promoted only if the committed last identifies it. CSV and metadata can be regenerated from the checkpoint after an interruption. Resume validates identity, settings and manifest, reads tensors on CPU before device restoration, and starts at the following epoch. An incomplete epoch may repeat. Matching runtime/device resumes restore available CUDA RNG state. Cross-runtime resumes restore portable state and use a recorded epoch-derived CUDA seed when CUDA RNG state is incompatible. Hardware, software and worker-count changes can affect reproducibility. Colab runs use a mounted persistent Drive for outputs and checkpoints. Use a unique run ID for each concurrent run, including across VMs.

Epoch profiles include synchronized wall-clock train and validation time, loader wait (including on-the-fly preprocessing and any overlapping I/O), metric computation time, throughput and peak CUDA allocated/reserved memory per phase. First-epoch timings include cold-start costs. Per-epoch rows record shape maxima and actual sample counts. Full duration estimates use measured per-phase throughput and exclude final reports, checkpoint writes and unmeasured overhead. Optional user-entered Colab CU/hour yields estimated CU and images/CU. Independent runs use the same quality protocol across GPUs. Compare throughput with hardware and precision identified, and reserve final inference comparisons for matched hardware.

## 21. Independent Pilot and Decision Rules (2026-11-27)

This section records the decisions in force during Pilot Research. The completed confirmation decisions and prospective Full policy are in §23.

### Scope and evidence

The Pilot tests whether weighting positive pixels improves localization on independent Validation images. Weighted U-Net passed all original Overfit criteria. Weighted SegFormer-B0 localized 12/12 targets with zero false positives at thresholds 0.80 and 0.85, with Pixel F1 below 0.50. Weighted DNANet improved across seeds 2026 and 2027 and reached Object F1 0.870 and Pd 0.833 under FPPI 0.10 at step 300 for both seeds, short of the complete Overfit requirements. The research brief explicitly approves SegFormer-B0 and DNANet as Pilot exceptions based on this localization evidence. All original Overfit criteria and records remain historical evidence. Native YOLO26n and YOLO26n-P2 were unsuccessful. Regression bias 0.375 improved the initial geometry and assignments of modified YOLO26n-P2, supporting the initialization hypothesis. It fell short of the complete Overfit criteria at 300 updates. All YOLO configurations are excluded from further training under the current budget. See the experiment log.

### Fixed comparison

| Architecture | Control | Weighted | Initial execution | AdamW LR |
|---|---|---|---|---:|
| U-Net | `pilot-unet-pw1-s2026` | `pilot-unet-pw1000-s2026` | Local RTX 3050 | 0.001 |
| DNANet | `pilot-dnanet-pw1-s2026` | `pilot-dnanet-pw1000-s2026` | Colab | 0.001 |
| SegFormer-B0 | `pilot-segformer-b0-pw1-s2026` | `pilot-segformer-b0-pw1000-s2026` | Local RTX 3050 | 0.0003 |

Train from scratch with base seed 2026, four epochs, physical batch 1, gradient accumulation 4 and FP16 AMP with initial scale 128. Use E01 at original resolution, bottom/right padding to a multiple of 32, valid-region loss and scoring, and Train-only horizontal flips (p=0.5). Preserve AdamW, scheduler settings and DNANet's four equal-weight heads with fused-head scoring from §20. The two arms within each architecture change only `pos_weight` (1 or 1000) in the existing 0.5 BCE + 0.5 Dice objective. The weighted BCE leaves the background term and valid-pixel denominator unchanged. Both arms use the same hardware class and software stack, seeded weights, epoch order and flips. Log the state digest before loading any resume state and record a digest of IDs and flip flags actually seen in each Train epoch.

Frozen Pilot manifest contains the 512 Train and 128 Validation IDs and two previously used Train-only implementation probes. The probes are excluded from optimization, scoring, and subset counts. Allocation is proportional within width × height strata by largest remainder, with seeded sampling without replacement (2026 for Train, 2027 for Validation as the derived stream) and manifest order preserved. Exact decoded-pixel hashes and canonical mask hashes are verified. Compare target areas using 8-connected components. The record and distribution summary are in Pilot preparation. Scene-level independence remains unconfirmed. Pilot is restricted to these development assets and produces Validation reports only.

### Metrics and checkpoint policy

- Compute Object F1@3px as the primary metric. At the frozen operating point also report Pd, object Precision, FPPI, Pixel F1, global IoU, nIoU, Fa, and mean matched localization error in pixels. Include sensitivity at 1 and 5 px, measured FROC points, and the best attainable Pd on the declared grid for FPPI caps 0, 0.10, 0.50, and 1.00. Within each cap choose highest Pd, then highest Object F1, lowest FPPI, and lowest threshold. Report N/A if the grid supplies no eligible point.
- Record online Train and independent Validation objective (total, BCE and Dice), unweighted foreground and background BCE over valid pixels (fused output for DNANet), and the Validation minus Train objective gap within each run. The gap includes augmentation and the fact that Train is measured during updates. Compare the weighted and control objectives descriptively as separate loss scales. Use unweighted class BCE and detection metrics for cross-arm comparisons.
- Report epoch counts, optimizer updates, skipped updates and AMP overflows, nonfinite failures, train and validation throughput, loader and metric time, peak allocated and reserved VRAM, and elapsed runner time. Use the benchmark in the preparation document to estimate Full cost.
- Save the first maximum of Validation Object F1@3px at 0.50 as `best.pt`. Sweep 0.05–0.95 in steps of 0.05 for that checkpoint, maximizing Object F1 with the existing tie-breaks. All preliminary performance targets must hold at this single selected point. Common-FPPI comparisons are separate operating points, each with its own measured threshold and metrics.
- Evaluate the same grid on each epoch's Validation predictions without an additional forward pass. Log grid maximum, threshold and companion metrics, gain versus 0.50, and Pd at common FPPI caps. This analysis does not control `best.pt`, the scheduler, or stopping. Patience 10 cannot end a four-epoch Pilot. The historical Train results establish a risk, including SegFormer's perfect localization at 0.80/0.85 alongside poorer pixel overlap, but do not establish the effect on independent Validation.
- **Prospective amendment for review.** If grid Object F1 exceeds 0.50-threshold F1 by at least 0.10 in two epochs with measurable FPPI ≤ 1 at the grid point, or a later epoch improves Pd at the FPPI ≤ 1 cap by at least 0.10 while fixed-threshold F1 is flat, review fixed-threshold ranking before an extension or Full. A candidate is per-epoch grid Object F1 restricted to measured points with FPPI ≤ 1, with ties resolved by lower FPPI, lower threshold and then earlier epoch. If no threshold is eligible, treat the epoch as having no eligible improvement. Keep the fixed 0.50 series for continuity. Predeclare and approve any changes to scheduler and stopping monitors separately. Any revised rule needs a paired prospective run or extension, and should be validated against the selection bias of searching more thresholds. The initial Pilot retains §9.

### Validity, extension, loss selection and Full readiness

| Decision | Rule |
|---|---|
| Strict validity | Require frozen membership and hashes, four complete epochs with 512 Train and 128 Validation frames each, independent Validation, complete metadata and Validation metrics, same initialization/order/flips and matched hardware/software within pair, finite losses, and 128 successful AdamW updates per epoch in both arms. Record all overflows and skipped updates. A numerical failure or unmatched update exposure requires review and a controlled paired retry before a clean comparison. |
| Preliminary performance | Reference targets at the single selected operating point are Object F1 ≥ 0.55, Pd ≥ 0.60, FPPI ≤ 1.0 and Pixel F1 ≥ 0.20. These targets guide triage and quantify shortfalls. A shortfall alone does not reject an architecture. |
| Extend Pilot | Consider a paired, predeclared equal extension if epoch 4 is still improving on fixed or swept Object F1 (≥ 0.05 versus epoch 3), Pd at FPPI ≤ 1 improves by ≥ 0.10, or the threshold mismatch trigger fires. Review class BCE and Pixel F1, finite updates, remaining budget, and the effect of Validation reuse. Correct technical validity failures before extending. The four-epoch run identity is fixed. Any extension needs a separately documented checkpoint lineage and approved paired schedule. |
| Select loss | Compare the two valid arms within each architecture. Prefer weight 1000 when Object F1 improves by ≥ 0.05 at the frozen points, Pd at FPPI ≤ 1 is maintained or improved, and Pixel F1 falls by no more than 0.05. Prefer weight 1 for a symmetric clear advantage. For an unresolved trade-off, use matched-cap FROC, localization, Pixel F1 and failure cases. Prefer the simpler weight 1 for a practical tie. Record the single-seed nature of the evidence and rationale for any override before Full. |
| Progress to Full | Require a valid pair, a documented loss choice, evidence of meaningful independent localization (positive detections and a viable FPPI-controlled point), acceptable segmentation trade-offs for the objective, and a measured time/VRAM/CU plan. If performance is weak but still improving or threshold-sensitive, review a paired extension. If neither arm shows usable evidence, review failure modes and defer that Full run. Start approved Full runs from scratch on complete Train/Validation. |

## 22. Remaining Roadmap

1. Specify the GPU benchmark and training infrastructure under the finalized §23 policy. Run the separately authorized benchmark and verify interruption recovery before Full launch.
2. Subject to launch approval and the measured budget, train U-Net, DNANet and SegFormer-B0 from scratch.
3. Optionally approve one or two controlled transfer-learning or fine-tuning configurations under §23.
4. Complete calibration, freeze the candidate roster and evaluate once on the development holdout per candidate. Release both test splits for final evaluation after the freeze and documented development decision.
5. Report uncertainty, errors, target subgroups and qualitative or explainability analysis under the frozen protocol.

## 23. E01 Full Training Protocol (2026-11-29)

Pilot Research is complete. U-Net and DNANet passed the joint independent confirmation. SegFormer-B0 passed on its own independent reserve and met all four criteria again at its frozen threshold in the joint comparison. The records support advancing three scratch configurations. Pilot checkpoints and thresholds remain evidence for the completed phase. Use fresh model and optimizer state and calibrate new thresholds for Full. Joint confirmation · SegFormer confirmation · DNANet Extended Pilot · Historical amendment proposal

### Training configuration

| Architecture | Approved variant | Trainable parameters | Initial LR | BCE pos_weight |
|---|---|---:|---:|---:|
| U-Net | `base_32` | 7,762,465 | 0.001 | 1000 |
| DNANet | `reference_deep_supervision` | 4,696,568 | 0.001 | 1000 |
| SegFormer-B0 | MiT-B0 | 3,711,265 | 0.0003 | 1000 |

Use the existing architecture-specific scratch initializers, seed 2026, and AdamW with one parameter group, weight decay `1e-4`, betas `(0.9, 0.999)` and epsilon `1e-8`. Use `0.5 × weighted BCE + 0.5 × Dice` with Dice epsilon `1e-6`, valid-pixel BCE reduction and equal per-image Dice weighting. Aggregate BCE by valid pixels and Dice by images over the actual accumulation window, including the final short window. DNANet trains with three auxiliary heads and the fused head, all weighted `0.25`. Score only its fused output. Preserve SegFormer's full-resolution bilinear logit reconstruction with `align_corners=False`. Candidate freeze · [U-Net notebook](notebooks/05_UNet.ipynb) · [DNANet notebook](notebooks/06_DNANet.ipynb) · [SegFormer notebook](notebooks/07_SegFormer.ipynb)

Use one IR channel, `I/255`, original resolution, right and bottom padding to multiples of 32, and masking of all padding, including padding added by collation. Apply the approved horizontal flip jointly to image and target in Train only with probability `0.5`. Use effective batch 4 and CUDA FP16 AMP with GradScaler initial scale 128 as the baseline. The inherited physical baseline is batch 1 with accumulation 4. Freeze the physical batch, accumulation, evaluation batching and runtime settings after benchmark review and before launch. Record runtime changes in the run lineage. Changing batch shape or precision requires scientific approval. Operations specification

### Frozen data roles

| Role | Images | Authorized use |
|---|---:|---|
| Full Train | 27,038 | Parameter updates and Train-side preflight or benchmark |
| Full Epoch Selection | 3,020 | Epoch scoring, checkpoint selection, scheduler, stopping and approved preflight or benchmark sampling |
| Joint Independent Confirmation | 320 | Consumed by Pilot confirmation and excluded from Full Training and selection |
| Full Calibration | 716 | Threshold selection after checkpoint freeze |
| Full Development Holdout | 716 | One prespecified evaluation per frozen candidate |
| Official Test | 8,130 | Final evaluation after candidate freeze and development decision |
| Clean Test | 7,954 | Exact-unique filtered subset of Official Test for the same final evaluation |

The versioned overlay covers all 4,772 parent Validation rows. Join overlay rows to parent Validation by `image_id` and verify their stored decoded-pixel hashes. Use `(original_split, image_id)` when crossing the original Train and Test namespace, since those splits reuse numeric IDs. Authorize access by resolved role and fingerprint. The metadata audit verified the listed counts, exact membership of the consumed 320, and the Official/Clean subset relation. All 31,810 retained development hashes are unique and disjoint from Official Test. Full Epoch Selection includes the marked 960 previously used frames from initial calibration, initial confirmation and the exploratory reserve. It also includes the separate 128 Pilot Validation frames. Track these as reused development observations. Recorded similarity groups have no crossings among the development roles in the metadata, but coverage is incomplete. Parent split · Frozen role overlay · Cohort freeze · [Consumption record](outputs/joint_independent_confirmation/confirmation_consumption.json)

Freeze the raw-file SHA-256 of the parent split (`39dcc1921e73db383876a579cafbda2656350f01a00a39229a4d29a403bcdcbc`) and role overlay (`f0185cb92ccca5e3b8151e7b653d16b5a0f0cea73ec3f1e622508c0090d5ed48`). A training or benchmark runtime may stage only authorized data. Keep the reserved sets' images and masks outside its cache and loader allowlist until the appropriate role is released.

### Epoch scoring and checkpoint ranking

Use the common metrics and deterministic matching in §§7–8. Score the original valid region with FP32 sigmoid, inclusive `p >= threshold`, 8-connected components and a 3 px matching tolerance. Reuse the same forward predictions across all thresholds. Use 0.05 through 0.95 in steps of 0.05 plus 0.96, 0.97, 0.98, 0.99, 0.995 and 0.999. Preserve 1 px and 5 px sensitivity at the frozen operating points in diagnostics and final stages. Keep fixed-threshold Object F1 at `0.50` and validation loss in the epoch history.

The primary operating point requires `TP > 0` and `FPPI <= 1.00`. Rank eligible points by highest unrounded Object F1, then lowest FPPI, then lowest threshold. Rank each epoch's primary point by the same rules and prefer the earlier epoch if all three match. Use the underlying counts or full-precision values for comparisons. An epoch with no feasible point is recorded as `N/A` with its reason and cannot become `best.pt`. Distinguish all points over budget from failure to produce a true positive at the budget. Retain the per-threshold counts, Object F1, Pd, FPPI and Pixel F1, and report available points and achieved FPPI under caps `0.01`, `0.10`, `0.50` and `1.00`. Apply the same feasibility and ranking order within each cap. Report missing points explicitly and keep the strict caps diagnostic. A calibration cap is evaluated again on each later split using that split's actual FP count and frame count.

The expanded grid changed U-Net's selected Pilot calibration threshold from `0.950` to `0.995` and calibration Object F1 from `0.655` to `0.818`. At those frozen points, joint confirmation FP fell from 322 to 103 on 320 frames, taking FPPI from `1.00625` to `0.321875`. This supports the expanded grid prospectively. Verify sensitivity above 0.95 in the target runtime with an FP32 reference audit on authorized development frames, and freeze the forward mode before Full. Calibration points · Confirmation points · Precision audit

### Scheduler, stopping and review

Use PyTorch `ReduceLROnPlateau` in `max` mode with factor `0.5`, patience `3`, absolute threshold `0`, cooldown `0`, minimum LR `1e-6` and scheduler epsilon `1e-8`. The historical scheduler used Object F1 at `0.50` with these plateau settings. For Full, observe the unrounded primary constrained Object F1 on Full Epoch Selection. Before the first feasible epoch, skip `scheduler.step`. The first feasible epoch sets the baseline. Afterward, call `scheduler.step` once per valid completed epoch using its feasible score, or `0.0` if the valid pass returned no feasible point. Its strict score improvement uses F1 alone. A plateau attempts LR reduction after the fourth consecutive non-improving observation. Record the LR actually used and the next LR. The monitor change is prospective and is motivated by fixed-threshold limitations. The Pilot and confirmation records did not compare convergence under the two monitors. Historical proposal · [PyTorch scheduler semantics](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html)

Track early stopping independently. Before the first feasible epoch the counter is inactive. The first feasible epoch initializes the best score and a zero counter. Only a strictly larger unrounded feasible F1 resets it. A tie or decline, or a valid epoch without a feasible point after initialization, adds one. A lower FPPI or threshold can replace `best.pt` at equal F1 while the scheduler and early-stopping counters still record no improvement. Stop when the counter reaches at least 10 and at least 12 epochs have completed. Count eligible observations before epoch 12. Persist the first-feasible flag, best F1, counter, scheduler state and checkpoint rank separately across resume. An interrupted or invalid epoch supplies no observation and is recovered under the technical procedure. On AMP gradient overflow with finite loss, skip the affected update, reduce the scale, and log the change in update exposure for review. A nonfinite loss or nonfinite gradients during FP32 training stop the attempt for diagnosis.

If epoch 12 completes without any feasible point, persist the verified epoch checkpoint and pause before epoch 13. Review coverage, labels and masks, the probability sweep, loss, FPPI and TP counts, precision, update exposure and remaining budget on authorized roles. Record a decision to continue unchanged or end the run. A changed scientific configuration requires explicit approval and documented lineage. Fifty epochs is the upper bound. Early stopping can complete earlier, and compute constraints can pause the run before the upper bound. An incomplete run or a run without a feasible checkpoint has no automatically releasable candidate.

Audit each run after the first one to three completed epochs, before starting epoch four. Review Train and Validation losses, Object F1, Pd, FPPI, Pixel F1, thresholds and feasibility, AMP behavior and skipped updates, actual Train and Validation throughput, peak memory, persistence and remaining CU. Record the outcome and budget. When valid and within budget, continue from the verified checkpoint using the already approved configuration. Any scientific change requires explicit approval and a lineage record. Audit and launch requirements

### Calibration, holdout and final testing

1. Optimize on Full Train and use Full Epoch Selection only for the training decisions above. Record the selected epoch and its provisional threshold for audit.
2. Freeze the selected checkpoint by run ID, epoch, SHA-256, effective configuration and split fingerprints. Freeze inference and numerical settings, preprocessing, postprocessing, metric definitions and the threshold grid before releasing Full Calibration.
3. Evaluate frozen weights on Full Calibration with the 25-point grid. Derive the primary and diagnostic budget points under the same TP, FPPI and tie rules. Freeze the resulting thresholds and missing-point statuses with the checkpoint and calibration manifest fingerprints. If no primary point is feasible, record it and review before releasing the holdout. Any proposed remedy needs a prospectively approved development plan. Diagnostic caps do not substitute for a missing primary point.
4. Evaluate each eligible candidate once on Full Development Holdout at its prespecified frozen thresholds, reusing predictions for all frozen points. Report actual FPPI and any cap violations, TP/FP/FN, Object F1, Pd, pixel metrics and localization, with 1 px and 5 px sensitivity at the same thresholds. Record the development decision and limitations. Keep holdout results out of checkpoint selection, threshold calibration, implementation debugging and configuration tuning.
5. After the development decision and freeze of all primary and approved transfer-learning candidates, release Official Test and Clean Test for a single final evaluation under the same settings. Use the same Official Test predictions to report the Clean Test subset. Treat both test estimates as dependent. Reserve both for final reporting and keep their results out of model selection, tuning and iterative debugging.

Any optional transfer-learning branch requires separate approval and a predeclared configuration and comparison before seeing holdout results that could influence it. Use the same Train and Epoch Selection roles, its own frozen checkpoint and Full Calibration thresholds, and the same evaluation protocol. Record source data and weights, license and overlap risks, adaptation to single-channel IR, unfrozen layers, schedule and the paired scratch comparator. If a candidate is conceived after exposure to holdout results, independent confirmation requires a separately approved, fresh holdout and documented lineage. Final test access waits for the approved candidate roster to be frozen and any optional branch to be resolved.

### Validity and remaining decisions

- The primary comparison uses one training seed. Frame-level paired bootstrap intervals are conditional on the observed frames and frozen checkpoints. They do not quantify training variability or establish independent scene sampling. Use a defensible group resampling unit if reliable groups become available.
- Exact duplicate filtering protects the retained development and Clean Test allocations. Official Test preserves source membership. The earlier similarity audit found 28 strict full-image and background pairs across retained development and each test view. Incomplete group and scene labels limit generalization claims. Record known development reuse, including the 960 frames, Pilot Validation and the consumed joint cohort. Similarity audit
- U-Net had four Pilot training epochs, and DNANet and SegFormer-B0 had eight. Results describe their evaluated checkpoints and operating points. The common protocol supports a controlled Full comparison. Physical batch, FP16 forward behavior near high thresholds, and the prospective scheduler signal can affect optimization or scores and must be documented.
- The eligible GPU and physical batch, measured cost, per-run budget allocation and implementation readiness remain open until the separate benchmark and infrastructure tasks. The approximately 200 CU plan is provisional. Completion of this protocol does not authorize a launch. The remaining scope is the three scratch runs and at most one or two separately approved transfer-learning or fine-tuning configurations. Pilot extensions, LR studies and Optuna are closed. Operations specification

## 24. E02 Supplementary YOLO26n-P2 Baseline (2026-11-30)

### Frozen model and local runtime

Use only Y02, the native `yolo26-p2.yaml` nano configuration from Ultralytics `8.4.214`, with strides 4, 8, 16 and 32, one infrared channel and class 0. Initialize from scratch with seed 2026 and the native P2 regression bias of 2. Preserve both training branches, native CIoU/BCE/ltrb L1, the 8 px STAL candidate floor, native assignment and the 50-epoch Progressive Loss horizon. Advance the native schedule once after each valid epoch. E02 excludes transfer learning, the historical bias modification, SVD, tiling and architecture or hyperparameter searches. [E02 notebook](notebooks/30_E02_YOLO_Baseline.ipynb)

Use AdamW with LR 0.001, weight decay 0.0005, betas (0.9, 0.999) and epsilon 1e-8. Use physical batch 2, accumulation 2, effective batch 4, CUDA FP16 training forward with GradScaler scale 128, FP32 loss and assignment, and FP32 validation at batch 1. Use zero workers, pinned host buffers, deterministic algorithms and fixed epoch permutations and flips. Native loss and BatchNorm see physical batches. Normalize native batch-scaled loss over the actual images in the accumulation group, including the final two-frame group.

### Roles and sample geometry

Use the exact §23 roles, counts, fingerprints and leakage boundaries. The benchmark further restricts reads to the frozen E01 sample manifest and stores only disposable measurements. Training uses Full Train and reads Full Epoch Selection solely for scoring and training decisions. Hold the consumed joint-confirmation cohort out of E02. Release Full Calibration only after the E02 candidate is frozen, then Full Development Holdout once under its frozen thresholds, then Official Test once with Clean Test derived from the same predictions. Use the common frozen candidate roster and final release rules in §23. Frozen benchmark manifest

Reuse verified mask-derived boxes from 8-connected components. Use uint8 infrared divided once by 255, original resolution, Train-only horizontal flip at probability 0.5 and zero-padding on bottom and right to a multiple of 32. Any mixed batch receives further bottom/right padding to its largest padded shape. Normalize training boxes in native edge coordinates against the collated canvas. Filter predictions by original-frame centers before clipping, then undo any flip and return to original pixel-center coordinates. Preserve native loss behavior, including background supervision over the padded grid.

### Object and box evaluation

Use one-to-one NMS-free inference. In FP32 apply the score floor 0.001, geometry filtering and the stable cap of 300 detections per image. Compare original-image centers of clipped prediction boxes with canonical mask-component centroids using §§7–8. Report Object Precision, Object F1, Pd, FPPI, matched centroid localization error and FROC at 3 px with 1 and 5 px sensitivity. Sweep the §23 grid plus 0.001, 0.002, 0.005, 0.01 and 0.02. These thresholds are inclusive detection-confidence values. Segmentation thresholds act on pixel probabilities and can change connected-component geometry.

Report the 0.01, 0.10, 0.50 and 1.00 FPPI operating points with their achieved FPPI, Pd, precision and F1. Require `TP > 0` and the cap for each point. Rank by highest unrounded F1, lowest FPPI and lowest threshold, recording the reason when a point is unavailable. The 1.00 cap governs checkpoint ranking and the earliest epoch wins a complete tie. Compute the ranked box PR curves and AP50, AP75 and mAP50–95 on retained detections before applying the operating-point threshold, with the §7 101-point AP definition. Box IoU measures continuous box overlap. Pixel IoU, Dice, nIoU and pixel false-alarm metrics apply to the E01 segmentation outputs.

### Persistence and authorization

Use the shared SHA-256-verified local checkpoint journal and distinct E02 run directories. Persist model, AdamW, plateau scheduler, GradScaler, all RNG states, input permutation and flips, optimizer and overflow counts, the native Progressive Loss counter and weights, and committed history. Save at cleared accumulation boundaries about every 15 minutes, after Train and after epoch scoring. A resume starts from the newest compatible verified boundary and may replay work since that commit.

The initial scientific authorization is run-bound and caps execution at one to three completed epochs. Review actual valid coverage, localization, feasibility, losses, AMP, observed throughput, checkpoint state and remaining budget before any extension. If extended, apply the §23 feasible-F1 plateau and stopping rules to detection scores, with patience 10, minimum 12 epochs, review after epoch 12 if no feasible point, and a maximum of 50. An extension and each protected data release require a separate decision. E02 measurements and instructions

## 25. Supplementary Transfer Learning and Training Entry Points (2026-11-30)

| Experiment | Initialization | Initial run ID | Train batch × accumulation | AdamW LR and decay |
|---|---|---|---|---|
| E02 | YOLO26n-P2 native Scratch, Y02 | `e02-scratch-s2026-01` | 2 × 2 | 0.001 and 0.0005 |
| E02 | YOLO26n-P2 partial official COCO transfer, Y02 | `e02-coco-ft-s2026-01` | 2 × 2 | 0.001 and 0.0005 |
| E06 | SegFormer-B0 native decoder with ImageNet-1K MiT-B0 encoder transfer | `full-segformer-b0-imagenet1k-ft-s2026` | 1 × 4 | 0.0003 and 0.0001 |

E06 is a new experiment identifier. Section 11 retains the retired E02–E05 representations. E02 in §§24–25 denotes the supplementary YOLO detection experiment. Both runs share the native single-class P2 architecture, optimization settings and detection evaluation in §24. The COCO variant transfers compatible stride-aligned tensors from the official RGB YOLO26n detector, sums the first convolution across input channels, and retains native initialization for new P2 components and the single-class classification towers. E06 maps the official ImageNet-1K MiT-B0 classification backbone into the existing SegFormer-B0 encoder. It sums the first patch-projection kernel across RGB channels, preserves its bias and retains the native decoder. Both use `I/255`, Full Train and Full Epoch Selection, seed 2026 and one full-network AdamW parameter group. All three use FP16 Train with GradScaler initially 128 and FP32 Epoch Selection with batch 1. The E06 precision settings passed the local stress panels and require separately authorized T4 verification. YOLO mapping · MiT-B0 mapping

E06 follows the §23 weighted BCE plus Dice loss, positive class weight 1000, valid-region masks, object and pixel metrics, scheduler and checkpoint ranking. E02 retains the §24 box metrics and reporting. Across all three configurations use the §23 constrained Object F1 ranking at 3 px with FPPI caps 0.01, 0.10, 0.50 and 1.00 and sensitivity at 1 and 5 px. Preserve Calibration, Holdout and Test release gates. The runner commits the initial state, periodically at cleared accumulation boundaries, after Train, after validation and at a controlled boundary. Local runs use the verified journal and a process lock. Colab uses the mounted Drive journal and the existing manual replacement confirmation. The initial scientific approval is explicitly bound to one completed epoch per run. Review that epoch before any extension. A benchmark result supplies evidence for a subsequent authorization. Operator report

## 26. SegFormer Full BatchNorm recalibration (2026-11-30)

E06 epoch 1 originally recorded Full Epoch Selection loss 9.808422 and 0 TP, 0 FP and 3,114 FN at all 25 thresholds across 3,020 validation frames. It selected no best checkpoint. A controlled evaluation with identical trainable parameters isolated the immediate failure to the decoder SyncBatchNorm running mean and variance, which did not match its evaluation activations. The historical cause of the drift remains unresolved. The accepted separate recovery evaluation recorded loss 0.212867, primary Object F1 0.869662, Pd 0.876365, precision 0.863061 and FPPI 0.143377 at threshold 0.995. It performed zero optimizer updates and preserved all trainable parameters bitwise. Failure analysis · Recovery result

Before every subsequent SegFormer Full validation, use the same recalibration for Scratch and ImageNet Fine-Tuning. Copy the current post-Train model into FP32 eval mode and run one unflipped Full Train frame at a time under inference mode on CPU. Use the native `I/255` and multiple-of-32 padding. Dropout and DropPath stay disabled. Use these eight Full Train IDs in order, the entries after the first 24 in the frozen SHA-256 order of `2026:<original_split>:<image_id>`: `00019800`, `00030088`, `00026852`, `00027128`, `00007703`, `00032216`, `00028091`, `00013504`. Use the allowlisted loader to verify each decoded image. Pool the pre-normalization activations of `decoder.fusion.1` across all spatial positions, including padding, with fresh FP64 count, mean and M2 accumulators. Set the copy's FP32 running mean and population variance (`M2 / count`) once. Preserve its BatchNorm counter. The next epoch recalculates moments from its own weights. The approved epoch-one buffers are tied to generation 8.

Validate the copy using the run's frozen scoring configuration and rank models and step the scheduler using these metrics. Every committed epoch stores the evaluation buffers, their digest, Full Train IDs and the source training generation alongside the exact training state. Evaluation reconstruction overlays the two buffers on that checkpoint's native model tensors. Training resume loads the native model and its original normalization buffers, optimizer, scheduler, GradScaler, RNG, plan and cursor. Recalibration and validation leave the training RNG and trainable parameters intact and perform zero optimizer updates.

### SegFormer selective FP32 correction (2026-12-01)

The matched Tesla T4 replay of E06 epoch 2 traced the first nonfinite activation to `aten.convolution.default` in `decoder.fusion.0`. Finite FP16 operands produced 21 Inf values on Full Train frame `00019637`. BatchNorm and the prediction head propagated the failure to the FP32 loss. Both the selective FP32 trial and the full-FP32 control completed the same four-frame accumulation with finite gradients and one verified temporary AdamW update.

For E01 SegFormer Scratch and E06 Fine-Tuning, execute only the decoder fusion convolution and its BatchNorm in FP32. Cast the concatenated decoder features to FP32 before convolution and feed the FP32 output directly to BatchNorm. Retain the original FP16 Train autocast elsewhere, FP32 loss, native model state and the eight-frame recalibration protocol above. Preserve input geometry, architecture, optimization, scheduling, augmentation and scoring.

E06 resumes at epoch 2, sample offset 584 and optimizer step 6,903 from verified generation 10. Commit generation 11 in the separate `g10-fusion-bn-fp32-v1` lineage, carrying the original training state and epoch-one selection history, with the accepted generation 9 best referenced through its original journal. Epoch 2 aggregates the committed FP16 prefix and the selective FP32 continuation. Record this transition in comparisons. E01 Scratch uses the same correction from its frozen initialization and stops after epoch 1 for review.

Before scientific launch, require a same-session CUDA preflight with two accumulation windows at each native Full Train resolution (720 × 480, 934 × 696, 992 × 742). Require finite activations, loss, gradients and model/optimizer state, two successful updates per resolution, and zero AMP overflows. Measure throughput and peak allocated/reserved VRAM in a separate pass without activation hooks. Discard all preflight updates and restore the scientific source state. Use only Full Train for preflight. [private evidence withheld]

The E06 `g8-bn8-v1` recovery lineage keeps the existing run ID and references the original, immutable generation 8 and failed epoch-one history by SHA-256. Its first committed generation (9) seeds model selection and observes the accepted recovered primary F1 exactly once in the restored ReduceLROnPlateau scheduler, preserving the optimizer learning rate. This branch starts Train at epoch 2 and pauses after epoch 5. The original journals, results and separate full recovery evaluation remain part of the scientific record. Recovery lineage manifest
