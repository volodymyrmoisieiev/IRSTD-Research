# Source licensing and attribution

Copyright (c) 2026 Volodymyr Moisieiev. The [MIT license](LICENSE) covers the author's own contributions, including the independent orchestration, preprocessing, evaluation, test and demo code. See the [prior review](SOURCE_REVIEW.md). The following component terms apply separately. No framework is vendored.

## Architecture implementations

- U-Net (Ronneberger, Fischer and Brox, 2015). Notebook 05 implements the grayscale model.
- DNANet (Li et al., 2022). Notebook 06 adapts attention, nested fusion and deep supervision. Preserve the [MIT notice](notices/DNANet.txt), copyright 2018 Jiwoon Ahn, also in cell 8.
- SegFormer (Xie et al., 2021). Distribute the MiT encoder and decoder adaptation in notebook 07 under the [NVIDIA Source Code License](notices/SegFormer.txt) for non-commercial research or evaluation only. The project changes input channels and output classes. [Reference revision](https://github.com/NVlabs/SegFormer/tree/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32). Retain the following notice.

> Copyright (c) 2021, NVIDIA Corporation. All rights reserved.
> This work is licensed under the NVIDIA Source Code License

- Ultralytics YOLO © Ultralytics. The YOLO workflow, including notebook 08, native diagnostics, transfer experiments and the combined application when linked with Ultralytics, is provided under [AGPL-3.0](notices/Ultralytics.txt). The MIT grant remains available for the author's own contributions. On 16 December 2026 the project published its adaptations for small target detection, including P2 configuration, loss integration, assignment tracing and decoding. [Corresponding project source](https://github.com/volodymyrmoisieiev/IRSTD-Research/tree/main) and [Ultralytics v8.4.214 source](https://github.com/ultralytics/ultralytics/tree/v8.4.214) are freely accessible. Preserve the source offer for network users and provide the source for deployed modifications. The separate NVIDIA model has its own terms.

## Weights

No weights are included or licensed here. The [inventory](release/v1.0.0/README.md) records target filenames and checksums for verification. Its URLs are reserved for a future release. NVIDIA MiT-B0 and Ultralytics yolo26n.pt initialization binaries must be obtained separately. Public redistribution of the eight trained artifacts remains unconfirmed.

## Data attribution

Training used IRDST-real from Sun et al., Receptive-Field and Direction Induced Attention Network for Infrared Dim Small Target Detection With a Large-Scale Dataset IRDST, IEEE Transactions on Geoscience and Remote Sensing (2023). See the [provider](https://xzbai.buaa.edu.cn/datasets.html) and [RDIAN](https://github.com/sun11999/RDIAN). IRSTD-1k, SIRST-V2 and NUDT-SIRST were used for evaluation only. See the [dataset links](https://github.com/volodymyrmoisieiev/IRSTD-Research/tree/main#readme). Only aggregate results are shared. Provider terms govern dataset access. No private acquisition agreement was available for review.
