"""Read native external assets at the input boundary of the frozen evaluator."""

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from pilot_data import decode, digest, pixel_digest


def decode_external_image(path):
    with Image.open(path) as image:
        if image.format != 'PNG' or image.mode not in {'L', 'RGB', 'RGBA', 'P'}:
            raise ValueError(f'Unexpected external PNG format: {path} ({image.mode})')
        mode = image.mode
        native = np.asarray(image)
        if mode == 'L':
            return native, native, mode, 'native_l'
        if mode in {'P', 'RGBA'}:
            rgba = np.asarray(image.convert('RGBA'))
            if np.any(rgba[..., 3] != 255):
                raise ValueError(f'Transparent pixels require an explicit interpretation: {path}')
            rgb = rgba[..., :3]
        else:
            rgb = native
        gray = np.asarray(image.convert('L'))
    achromatic = np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 1], rgb[..., 2])
    if achromatic and not np.array_equal(gray, rgb[..., 0]):
        raise ValueError(f'Achromatic decoding changed intensity values: {path}')
    return native, gray, mode, 'achromatic_exact' if achromatic else 'pillow_luma'


def read_image(project, row):
    path = Path(project) / row['image_path']
    if digest(path) != row['image_sha256']:
        raise ValueError(f'External image SHA-256 differs: {path}')
    _, gray, mode, decoder = decode_external_image(path)
    shape = (int(row['image_height']), int(row['image_width']))
    if (gray.shape != shape or gray.dtype != np.uint8 or mode != row['source_image_mode']
            or decoder != row['input_decode'] or pixel_digest(gray) != row['pixel_sha256']):
        raise ValueError(f'External image geometry or decoded input differs: {path}')
    return gray


def read_frame(project, row):
    image = read_image(project, row)
    path = Path(project) / row['mask_path']
    if digest(path) != row['mask_sha256']:
        raise ValueError(f'External mask SHA-256 differs: {path}')
    mask = decode(path, annotation=True)
    values = set(map(int, np.unique(mask)))
    if mask.shape != image.shape or not (values <= {0, 1} or values <= {0, 255}):
        raise ValueError(f'Invalid binary external mask or geometry: {path}')
    mask_values = ';'.join(map(str, sorted(values)))
    if (mask_values != row['mask_values'] or np.count_nonzero(mask) != int(row['mask_foreground_pixels'])):
        raise ValueError(f'External mask signature differs: {path}')
    return image, mask > 0


def read_box_labels(path, width, height):
    rows = Path(path).read_text(encoding='utf-8-sig').splitlines()
    boxes = []
    for row in rows:
        x0, y0, x1, y1 = map(float, row.split())
        if (not all(map(math.isfinite, (x0, y0, x1, y1)))
                or not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height)):
            raise ValueError(f'Invalid source XYXY box in {path}: {row}')
        boxes.append([x0, y0, x1, y1])
    if not boxes:
        raise ValueError(f'No source XYXY boxes in {path}')
    return boxes


def read_kaggle_frame(project, row):
    image = read_image(project, row)
    path = Path(project) / row['box_path']
    if digest(path) != row['annotation_sha256']:
        raise ValueError(f'Kaggle annotation SHA-256 differs: {path}')
    boxes = read_box_labels(path, image.shape[1], image.shape[0])
    if boxes != json.loads(row['source_boxes_xyxy']) or len(boxes) != int(row['target_count']):
        raise ValueError(f'Kaggle box signature differs: {path}')
    boxes = np.asarray(boxes, dtype=np.float64)
    return image, {'boxes': boxes, 'centers': (boxes[:, :2] + boxes[:, 2:]) / 2}
