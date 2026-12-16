from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


FILE_TYPES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
FORMATS = {"PNG", "JPEG", "BMP", "TIFF"}


def read_image(path):
    path = Path(path)
    try:
        with path.open("rb") as stream, Image.open(stream) as image:
            if image.format not in FORMATS:
                raise ValueError("Choose a PNG, JPEG, BMP or TIFF image.")
            png_16_bit = False
            if image.format == "PNG":
                stream.seek(24)  # The IHDR bit-depth field also covers RGB and RGBA PNGs.
                png_16_bit = stream.read(1) == b"\x10"
            tiff_depths = image.tag_v2.get(258, (8,)) if image.format == "TIFF" else (8,)
            if png_16_bit or max(tiff_depths) > 8 or image.mode in ("I", "F") or image.mode.startswith("I;16"):
                raise ValueError("High-bit-depth thermal images are unsupported. Use a validated 8-bit image.")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Choose a single-frame image.")
            gray = np.asarray(image.convert("L"))
            display_mode = "RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB"
            original = gray if image.mode in ("1", "L") and display_mode == "RGB" else np.asarray(image.convert(display_mode))
            return original, gray
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as error:
        raise ValueError("The image could not be decoded or is too large.") from error


def colorize(values, palette):
    index = np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(index, palette), cv2.COLOR_BGR2RGB)


def detection_view(original, prediction):
    if original.ndim == 2:
        canvas = cv2.cvtColor(original, cv2.COLOR_GRAY2RGB)
    else:
        canvas = original[..., :3].copy()
    height, width = canvas.shape[:2]
    minimum = max(14, round(max(width, height) * 0.025))
    limits = np.array([width, height]) - 1
    for index, box in enumerate(prediction.boxes):
        center = (box[:2] + box[2:]) * 0.5
        half_size = np.maximum((box[2:] - box[:2]) * 0.5 + 2, minimum / 2)
        start = tuple(np.clip(np.floor(center - half_size), 0, limits).astype(int))
        end = tuple(np.clip(np.ceil(center + half_size), 0, limits).astype(int))
        cv2.rectangle(canvas, start, end, (15, 23, 42), 4)
        cv2.rectangle(canvas, start, end, (82, 255, 188), 2)
        if prediction.scores is not None and width >= 48 and height >= 28:
            text = f"{prediction.scores[index]:.2f}"
            origin = (min(start[0], width - 36), start[1] - 4 if start[1] >= 16 else min(height - 2, end[1] + 13))
            cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.38, (15, 23, 42), 3, cv2.LINE_AA)
            cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.38, (82, 255, 188), 1, cv2.LINE_AA)
    return canvas


def grad_cam_view(original, heatmap):
    base = cv2.cvtColor(original, cv2.COLOR_GRAY2RGB) if original.ndim == 2 else original[..., :3]
    colors = colorize(heatmap, cv2.COLORMAP_INFERNO)
    alpha = (0.65 * heatmap)[..., None]
    return np.rint(base * (1 - alpha) + colors * alpha).astype(np.uint8)
