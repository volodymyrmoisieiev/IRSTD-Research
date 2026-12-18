# Infrared small target detection

**How well do models trained on IRDST-real transfer to unseen datasets?** SegFormer-B0 led on both IRDST splits and the external pool. U-Net led on IRSTD-1k alone. COCO initialization gave YOLO its best in-domain score, but both scratch checkpoints outscored both COCO checkpoints externally.

This educational coursework project supports academic, non-commercial research and evaluation. This purpose statement leaves upstream licenses unchanged. See [rights and attribution](THIRD_PARTY_NOTICES.md) and [prepublication audit](docs/GITHUB_RELEASE_READINESS.md). Dataset images are excluded.

## Repository guide

Start with [reproduction instructions (Українською)](REPRODUCIBILITY.md). Run commands from the repository root. The public checks use saved results and require no GPU.

- [Notebooks and experiment configurations](notebooks/) cover data preparation, training and evaluation. The [protocol](EXPERIMENT_PROTOCOL.md) stays at the path used by the experiment packages.
- [Analysis scripts](scripts/analysis/) read saved measurements. [Results](results/) group tables and plots by experiment. [Figures](figures/) contains overview charts.
- [Integrity and provenance](repro/), [release records](release/v1.0.0/), [technical audit](docs/GITHUB_RELEASE_READINESS.md) and [source review](SOURCE_REVIEW.md) document the published files.

## Additional analyses

1. [Test sensitivity](results/final_test/sensitivity_analysis/README.md) examines the effect of excluding 28 similar frames.
2. [External evaluation](results/cross_dataset/extended_analysis/README.md) breaks down errors across datasets and empty frames.
3. [Training resources](results/training_efficiency_analysis/README.md) documents 70.423 GPU-hours for training and validation across five runs. Multi-seed budgets are projections. No additional runs were performed.
4. [Detection by target characteristics](results/extended_detection_analysis/README.md) and [Pd–FPPI curves](results/extended_detection_analysis/segmentation_pd_fppi/README.md) use saved predictions.
5. [Computational efficiency](results/computational_efficiency_analysis/README.md) compares eight checkpoints on 8,130 Official Test frames. The [46-frame Full Train benchmark](results/computational_efficiency_analysis/full_train_46_timing.csv) ran during calibration, separately from the 716-frame calibration pass.

Full replay of analyses 1, 2 and 4 requires authorized private inputs. The training totals and efficiency comparisons can be checked from public aggregates.

## Source and demo

Browse [EDA and preprocessing](notebooks/), [training tools](packaging/), [tests](tests/) and the [demo](demo/README.md). The model notebooks implement [U-Net](notebooks/05_UNet.ipynb), [DNANet](notebooks/06_DNANet.ipynb), [SegFormer-B0](notebooks/07_SegFormer.ipynb) and [YOLO26n-P2](notebooks/08_YOLO.ipynb). See the [MIT license](LICENSE) and [component terms](THIRD_PARTY_NOTICES.md).

Run `python -B verify.py` from the root to check the source and results without weights.

The eight checkpoints are listed for [GitHub Release v1.0.0](https://github.com/volodymyrmoisieiev/IRSTD-Research/releases/tag/v1.0.0) (378 MB total). Use Python 3.12, a short checkout path and a filesystem supporting hard links. From the repository root, run the following commands to download and install missing checkpoints, then verify the installed files offline.

```sh
python -B download_weights.py
python -B download_weights.py --check
```

Check [redistribution restrictions](THIRD_PARTY_NOTICES.md) and asset availability before use. The downloader checks each file’s size and SHA-256 against the [release manifest](release/v1.0.0/checkpoints.json) before installation. For offline installation, place all eight files under `release-assets/v1.0.0/` using their original names and run `python -B download_weights.py --assets-dir release-assets/v1.0.0`.

Follow the [demo setup](demo/README.md) for dependencies, then run `python -B -m demo.check_weights` for synthetic CPU inference or `python -B -m demo.app --device cpu` for the interface. The [release inventory](release/v1.0.0/README.md) maps the ten Best and Final selections to files. U-Net and SegFormer each share one file across both selections.

## Engineering walkthrough

1. **Compare masks and boxes.** The [protocol](EXPERIMENT_PROTOCOL.md) defines a common object-level matching rule. The [training history](results/training/epochs.md) separates epoch selection from test performance.
2. **Freeze the evaluation.** The [operating points](results/final_test/frozen_operating_points.json) carry calibration thresholds across splits. The [demo registry](demo/registry.py) checks model identities and configuration fingerprints.
3. **Audit offline.** Run `python -B verify.py` from the root with Python 3.12. It checks hashes, notebook syntax, the evaluator and the comparison below using only the standard library. No downloads, model execution or private data are required.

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
- Frozen evaluation used batch 1, FP32 and NVIDIA L4. [Configuration](results/final_test/frozen_configuration.json) and [external runtime](results/cross_dataset/runtime.json) record conditions. See the [protocol](EXPERIMENT_PROTOCOL.md).

## Limitations

Scene independence is unconfirmed. The 3,267 external frames contain 3,852 objects, including a synthetic dataset and 510 empty SIRST-V2 frames. The pool overlaps its three components. Do not sum overlapping splits or select deployment thresholds from these tables. For example U-Net reached 1.0752 FPPI on SIRST-V2 despite the 1.00 calibration cap. Different annotation conventions, domain shift and hardware limit generalization. This is a single-seed comparison.

[Training intensity distributions](figures/pixel_intensity_histogram.png) · [Split area distributions](figures/area_distributions.png) · [DNANet pilot FROC only](figures/froc_comparison.png) · [Empty demo](figures/1366x768-empty.png)

## Setup

Create and activate a Python 3.12 virtual environment with `python -m venv .venv`. Install `python -m pip install -r requirements.txt` for EDA. Use separate environments for [demo](demo/README.md), Colab and E06 pins under notebooks, and synthetic tests. For tests install `repro/requirements-offline.txt` with pip -r, then run `python -B -m unittest discover -s tests -p test_preprocessing.py` and repeat with test_model_reporting.py. Other suites may train, access Drive or require private fixtures. Avoid blanket execution.

## Data access

Follow each provider’s access, citation and use terms before retrieval. Restore under data/raw using these directory names.

- [IRDST](https://github.com/sun11999/RDIAN#dataset) by Sun et al. — IRDST/IRDST_real with images, masks, boxes and center train/test subtrees. Expect 32,523 train and 8,130 test records. Original RAR SHA-256 `827b51b14527384c7784e68d425d881fc703f67ab37e0245d2a2ad89791b0f3b`.
- [ISNet](https://github.com/RuiZhang97/ISNet/tree/c5a7548a9abca04208fdf7bd5a5ee97e33cc056d) — IRSTD-1k with IRSTD1k_Img and IRSTD1k_Label. Exclude 85 ambiguous masks from 1,001 pairs.
- [Open-SIRST-V2](https://github.com/YimianDai/open-sirst-v2/tree/a927e5c67a7d2e22c7c96b54703ffe9ae01a1f35) — SIRST-V2 with mixed and original annotations. The recorded ZIP was locally assembled.
- [NUDT-SIRST](https://github.com/YeRen123455/Infrared-Small-Target-Detection) — NUDT-SIRST with images and masks. Original [SIRST](https://github.com/YimianDai/sirst) and Kaggle audit data are separate.

Use notebooks 01–04 for data checks and splits, 05–09 for models and runner, 10–23 for diagnostics and selection, 24–29 for training and independent notebook 27, 30–34 for supplementary runs and 35–37 for external evaluation. Rebuild or obtain authorized processed roles and compare [recorded digests](repro/provenance.json) before replay. Retrieve initialization files separately using the pinned sources and hashes in segformer_transfer.py and e02_yolo_transfer.py. For accepted weights follow the [release guide](release/v1.0.0/README.md). See the readiness report for private dependencies and replay differences.
