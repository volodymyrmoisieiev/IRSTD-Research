# Infrared small target detection

**How well do models trained on IRDST-real transfer to unseen datasets?** SegFormer-B0 led on both IRDST splits and the external pool. U-Net led on IRSTD-1k alone. COCO initialization gave YOLO its best in-domain score, but both scratch checkpoints outscored both COCO checkpoints externally.

Academic coursework by Volodymyr Moisieiev. This results edition contains aggregate metrics and figures. The source and model release is pending.

## Checkpoint comparison

Object F1 uses a 3 px tolerance and a calibration budget of 1.00 false positive per image (FPPI). Clean Test is a subset of Official Test. External F1 pools object counts across datasets, so each object contributes equally.

| Checkpoint | Threshold | Official Test F1 | Clean Test F1 | External F1 | Model FPS | End-to-end FPS |
|---|---:|---:|---:|---:|---:|---:|
| unet-e12 | 0.95 | 0.9676 | 0.9672 | 0.5847 | 27.80 | 26.32 |
| dnanet-e10 | 0.999 | 0.9460 | 0.9457 | 0.5706 | 5.68 | 5.62 |
| dnanet-e12 | 0.999 | 0.9411 | 0.9407 | 0.5040 | 5.70 | 5.63 |
| segformer_imagenet-e12 | 0.95 | 0.9716 | 0.9712 | 0.6340 | 53.66 | 48.89 |
| yolo_scratch-e11 | 0.35 | 0.9064 | 0.9062 | 0.2168 | 41.91 | 37.74 |
| yolo_scratch-e12 | 0.35 | 0.9006 | 0.8997 | 0.2576 | 41.89 | 37.74 |
| yolo_coco-e08 | 0.25 | 0.9308 | 0.9302 | 0.1562 | 41.48 | 37.36 |
| yolo_coco-e12 | 0.3 | 0.9121 | 0.9114 | 0.1976 | 41.83 | 37.69 |

Throughput is in images per second on the recorded NVIDIA L4 test run (batch 1, FP32). Model FPS covers the forward pass. End-to-end FPS includes preprocessing and postprocessing, starting from a decoded image and excluding file I/O. Both use mean latency. These measurements are hardware-specific.

[Official and clean scores](results/final_test/full_test_metrics.csv) · [External scores](results/cross_dataset/cross_dataset_metrics.csv) · [Test timings](results/final_test/runtime_metrics.csv) · [F1 chart](figures/comparison.svg)

## Study design

- Seed 2026. Use 27,038 training frames and 3,020 for epoch selection. Reserve 320 for independent confirmation outside full training, 716 for calibration and 716 for development holdout. The role overlay uses seed 20261129.
- Divide single-channel uint8 inputs by 255, pad bottom and right to multiples of 32 and score only valid pixels. U-Net uses encoder–decoder skips. DNANet uses dense nested fusion and deep supervision. SegFormer combines a MiT-B0 ImageNet encoder with a segmentation decoder and recovered BN8 statistics. These models use sigmoid maps and 8-connected components. YOLO26n-P2 predicts boxes with a fine-scale head, one-to-one decoding and stable ranking without NMS. Compare scratch and partial COCO initialization.
- Match objects one-to-one by maximum cardinality then minimum distance. Select thresholds on calibration only by unrounded F1 under the FPPI cap with positive true positives, breaking ties by lower FPPI then threshold. Retain 1 and 5 px sensitivity tests, unavailable points and cap failures. Blank cells are not zeros.
- Frozen evaluation used batch 1, FP32 and NVIDIA L4.

## Limitations

Scene independence is unconfirmed. The 3,267 external frames contain 3,852 objects, including a synthetic dataset and 510 empty SIRST-V2 frames. The pool overlaps its three components. Do not sum overlapping splits or select deployment thresholds from these tables. For example U-Net reached 1.0752 FPPI on SIRST-V2 despite the 1.00 calibration cap. Different annotation conventions, domain shift and hardware limit generalization. This is a single-seed comparison.

[Training intensity distributions](figures/pixel_intensity_histogram.png) · [Split area distributions](figures/area_distributions.png) · [DNANet pilot FROC only](figures/froc_comparison.png)

## Data sources

- [IRDST](https://github.com/sun11999/RDIAN#dataset) by Sun et al.
- [ISNet](https://github.com/RuiZhang97/ISNet/tree/c5a7548a9abca04208fdf7bd5a5ee97e33cc056d)
- [Open-SIRST-V2](https://github.com/YimianDai/open-sirst-v2/tree/a927e5c67a7d2e22c7c96b54703ffe9ae01a1f35)
- [NUDT-SIRST](https://github.com/YeRen123455/Infrared-Small-Target-Detection)
