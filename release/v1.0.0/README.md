# IRSTD Research v1.0.0

## Model assets

Eight unmodified training artifacts total 377,902,978 bytes. [Manifest](checkpoints.json) · [SHA-256 checksums](SHA256SUMS) · [Redistribution review](../../THIRD_PARTY_NOTICES.md)

| Checkpoint | Demo aliases | Original filename | Bytes |
|---|---|---|---:|
| unet-e12 | best, final | `fa92f6734d404893b219a4d452cd46d0.pt` | 93,441,979 |
| dnanet-e10 | best | `best.pt` | 57,150,993 |
| dnanet-e12 | final | `last.pt` | 57,168,657 |
| segformer_imagenet-e12 | best, final | `32558d1a7ebd42e3935478801c2bd4ad.pt` | 45,046,157 |
| yolo_scratch-e11 | best | `8f1b0fbc834d4a3abf1a468f31432885.pt` | 31,277,206 |
| yolo_scratch-e12 | final | `8bd218969a37431c868d7ab47a4a2888.pt` | 31,290,390 |
| yolo_coco-e08 | best | `e31613f12b7347eab9fa21acbd8499c9.pt` | 31,237,526 |
| yolo_coco-e12 | final | `7eb02fbd0ea8419ab7b9d91e68f477be.pt` | 31,290,070 |

The original training filename is the GitHub asset name. The manifest’s `source` is its installation path. The `member` field refers only to the private evaluation ZIP. Do not rename best.pt or last.pt.

## Installation

Use Python 3.12 at the repository root on a filesystem supporting hard links. Use a short checkout path on Windows. Run `python -B download_weights.py` to download and verify all eight checkpoints from [GitHub Release v1.0.0](https://github.com/volodymyrmoisieiev/IRSTD-Research/releases/tag/v1.0.0). For offline installation run `python -B download_weights.py --assets-dir release-assets/v1.0.0` with all eight files present. Check the installation with `python -B download_weights.py --check`. After installing [demo dependencies](../../demo/README.md), run `python -B -m demo.check_weights` to test every model on CPU.

Authorized users of the original private bundle can still use `--archive PATH` or `--from-env` with a direct HTTPS URL in IRSTD_AUTHORIZED_URL. That mode also installs the verified private ZIP. Never upload the ZIP, which contains split data.

