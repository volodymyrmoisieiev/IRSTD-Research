# Local demo

Use a short Windows checkout and activate a separate Python 3.12 environment. These are the original CUDA 13.0 installation pins. See [access requirements](../release/v1.0.0/README.md) first.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1+cu130 torchvision==0.29.1+cu130
python -m pip install -r demo/requirements.txt
python -B download_weights.py
python -B download_weights.py --check
python -B -m demo.check_weights
python -m demo.app --device cpu
```

The downloader retrieves all eight checkpoints from [GitHub Release v1.0.0](https://github.com/volodymyrmoisieiev/IRSTD-Research/releases/tag/v1.0.0). For [offline installation](../release/v1.0.0/README.md#installation), use `python -B download_weights.py --assets-dir release-assets/v1.0.0`. The CPU check uses a synthetic grayscale image and requires no private bundle.

The registry reads results/final_test. Open localhost port 7860. Use authorized 8-bit images. Color inputs are converted to grayscale. Best and Final share one file for U-Net and SegFormer. Segmentation exposes masks and probability maps. YOLO exposes boxes. Grad-CAM is exploratory.

![Empty interface](../figures/1366x768-empty.png)
