# Prior MIT source review

This historical review covers the smaller source edition. The full export includes additional files and the full versions of pilot_data.py, test_model_reporting.py and verify.py. See [current component terms](THIRD_PARTY_NOTICES.md) for the additional scope.

# Source and licensing review

Volodymyr Moisieiev authorized [MIT](LICENSE) for his own contributions. The research used AI-assisted coding. “Project code” below means the review found evidence of project development and no specific conflicting source. It does not certify independent creation of every line. Keep both copyright notices. No license for data, software installed separately or model weights is implied.

## Included files

Paths for notebooks and their helpers are relative to notebooks/. Cell numbers below count from zero, including Markdown cells, in the reviewed full candidate.

| File | Classification and evidence |
|---|---|
| 01_EDA.ipynb | Project analysis of corpus layout, masks and distributions. No saved data outputs. |
| 02_Preprocessing.ipynb | Project alignment, valid masks and SVD residual functions. The portable font setting replaces the research environment setting. |
| 03_Data_Leakage.ipynb | Project audit code. Provider and paper references describe inputs. No provider implementation identified. |
| 04_Dataset_Splitting.ipynb | Project split and validation logic. No split files included. |
| 05_UNet.ipynb | Project implementation of the [U-Net architecture](https://arxiv.org/abs/1505.04597). GroupNorm blocks, generated channel lists, paired ModuleLists and explicit shape checks. No specific upstream code match identified. |
| 06_DNANet.ipynb | **Mixed.** Architecture cells 17, 19 and 21 implement the declared adaptation of [Li et al.](https://doi.org/10.1109/TIP.2022.3199107), including attention, nested fusion and deep supervision. Treat architecture helpers as covered too. Project data, metrics and training integration surround the adaptation. The notebook retains the MIT notice in cell 8. |
| 35_Cross_Dataset_Duplicate_Audit.ipynb | Project audit using notebook 03 helpers. No source archives or per-frame records included. |
| box_metrics.ipynb | Source edition extract. Two shared functions from 05 and seven project metrics from 08 cells 29, 31 and 51. Only math and NumPy are imported. No model construction, decoding, loss, assignment hooks, native configuration or Ultralytics implementation. |
| model_reporting.py | Project sweeps, FPPI summaries, error analysis and plots. Uses external packages through their APIs. |
| pilot_data.py | Project manifest selection and integrity checks. Removed the private bundle writer and command-line entry point. |
| training_state.py | Project run policy, state handling and profiling. Model identifiers in configuration checks do not include those implementations. |
| tests/test_preprocessing.py | Original synthetic alignment tests. |
| tests/test_model_reporting.py | Project tests scoped to 05 and 06 plus the extracted box functions. No tests against 07 or the full 08 notebook. |
| scripts/analysis/comparison.py and verify.py | Publication tools for CSV aggregation, integrity and static checks. |
| results/, figures/, EXPERIMENT_PROTOCOL.md | Project-generated aggregate tables, plots and historical methods. References to absent local files are labeled. No sample frames or third-party paper figures. |

**DNANet notice.** The [pinned implementation](https://github.com/YeRen123455/Infrared-Small-Target-Detection/blob/21584be00d19bc3080c78deee0953af250bed99b/model/model_DNANet.py) is covered by the repository’s [MIT text at that revision](https://github.com/YeRen123455/Infrared-Small-Target-Detection/blob/21584be00d19bc3080c78deee0953af250bed99b/LICENSE). Its named copyright holder is Jiwoon Ahn (2018). Preserve the [complete upstream notice](notices/DNANet.txt) alongside the project license.

## Evidence and limits

No Git history was available in the research tree. The project provenance notes identify the U-Net paper and describe one-to-one matching. A syntax-tree comparison of named function and class definitions against the pilot archive matched 36/36 names in preprocessing, 38/40 in U-Net and 39/39 in reporting. The final-test support archive matched 36/36, 40/40 and 39/39 respectively. DoubleConv, UNet and match_objects also matched the full-training v1.1.1 package. This establishes continuity across local snapshots. The comparison ignores formatting and comments and does not determine initial authorship.

The matcher encodes distance and stable tie order with integer costs. Targeted searches of distinctive helper names and error strings yielded no matching public source. Common public implementations by [milesial](https://github.com/milesial/Pytorch-UNet/tree/master/unet) and [Buda](https://github.com/mateuszbuda/brain-segmentation-pytorch/blob/master/unet.py) use named stages and BatchNorm. The inspected code differs structurally. Shared architecture concepts and ordinary PyTorch idioms alone are weak evidence of copying. The search was limited to accessible material.

## Excluded files and conditions for reconsideration

| Full candidate path | Specific issue |
|---|---|
| notebooks/07_SegFormer.ipynb | Cells 16–29 implement the MiT encoder and decoder and cell 4 pins NVIDIA source files. Direct derivation is unresolved. [Pinned terms §§3.1–3.3](https://github.com/NVlabs/SegFormer/blob/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/LICENSE) restrict covered derivatives to noncommercial research or evaluation. Establish independent provenance or retain required terms and notices separately before inclusion. |
| notebooks/08_YOLO.ipynb | Cells 17, 21, 24 and 27 integrate native model configuration, loss, assignment tracing and decoding. The integration uses [Ultralytics v8.4.214](https://github.com/ultralytics/ultralytics/blob/v8.4.214/LICENSE). Before distributing this workflow, determine scope under AGPL §§4–6 and 13 or document alternative permission. Imports and hooks alone do not establish copying. |
| notebooks/segformer_transfer.py | Project loader for [NVIDIA initialization](https://huggingface.co/nvidia/mit-b0#license). Omitted with 07. Separate model terms apply to the binary. |
| notebooks/e02_yolo_transfer.py | Project loader for [COCO initialization](https://github.com/ultralytics/assets/releases/tag/v8.4.0). Omitted with 08. No binary grant inferred from the loader. |
| notebooks/12_YOLO_STAL_Diagnostics.ipynb, 13_YOLO_Initial_Geometry.ipynb, 14_YOLO_P2_Bias_Overfit.ipynb, 30_E02_YOLO_Baseline.ipynb | Native Ultralytics diagnostics and experiments. Outside the retained workflow. No separate copied implementation established from imports. |
| demo/frozen.py and tests/test_e02_yolo_transfer.py | Depend on omitted integrations. No independent license blocker identified for these wrappers. |

The remaining orchestration, private package builders, demo, installer, release metadata and integration tests are omitted for scope and missing inputs. No blanket infringement or licensing finding applies to them. Dependencies are installed separately. The project ships no vendored framework, dataset, model archive or checkpoint.
