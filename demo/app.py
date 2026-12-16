import argparse
import json
import logging
import os
from dataclasses import dataclass, field
from functools import partial
from html import escape
from pathlib import Path
from uuid import uuid4

from .registry import DEFAULT_MODEL, DEFAULT_VIEWS, OUTPUTS, VIEWS, ModelRegistry

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("GRADIO_TEMP_DIR", str(OUTPUTS / "gradio"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(OUTPUTS / "ultralytics"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("MPLCONFIGDIR", str(OUTPUTS / "matplotlib"))

import cv2
import gradio as gr
import numpy as np
import torch

from .images import FILE_TYPES, colorize, detection_view, grad_cam_view, read_image
from .inference import Explanation, ImageInference, Prediction


TITLE = "Infrared Small Target Detection — Research Demo"
CSS_PATH = Path(__file__).with_name("interface.css")
ENGLISH_LOCALE = """
async () => {
  // Gradio 6.33 exposes its locale setter through the loaded frontend module.
  const core = performance.getEntriesByType("resource").find(({name}) => {
    const url = new URL(name);
    return url.origin === location.origin && /\\/assets\\/core-[\\w-]+\\.js$/.test(url.pathname);
  });
  if (core) (await import(core.name)).changeLocale("en");
}
"""
PROBABILITY_LEGEND = '<div class="probability-legend" aria-label="Probability scale from zero to one">0<span></span>1</div>'


@dataclass
class Session:
    key: tuple
    original: np.ndarray
    gray: np.ndarray
    prediction: Prediction | None = None
    explanation: Explanation | None = None
    export: str | None = None
    rendered: dict = field(default_factory=dict)


def write_box_export(session, checkpoint):
    prediction = session.prediction
    row = checkpoint.record
    height, width = session.gray.shape
    boxes = [{"xyxy": box.tolist()} for box in prediction.boxes]
    if prediction.scores is not None:
        for box, confidence in zip(boxes, prediction.scores, strict=True):
            box["confidence"] = float(confidence)
    payload = {
        "model": row["title"], "training": checkpoint.training,
        "checkpoint": row["id"], "checkpoint_sha256": row["sha256"],
        "threshold": checkpoint.threshold, "width": width, "height": height,
        "coordinates": "xyxy continuous edges in original pixels, with first pixel center at (0, 0)",
        "detections": boxes,
    }
    directory = OUTPUTS / "detections"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{row['id']}-{uuid4().hex}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return str(path)


def metadata(items, *, results=False):
    fields = "".join(f"<div><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>" for label, value in items)
    css_class = "irstd-meta irstd-result-meta" if results else "irstd-meta"
    return f'<dl class="{css_class}">{fields}</dl>'


def runtime_metadata(checkpoint, device):
    return metadata([
        ("Calibrated threshold", f"{checkpoint.threshold:g} · Epoch {checkpoint.record['epoch']} · FPPI ≤ 1.00"),
        ("Compute device", device.removeprefix("NVIDIA GeForce ")),
    ])


def result_metadata(status, session, checkpoint, show_cam):
    if session is None or session.prediction is None:
        return f'<p class="irstd-status-message" role="status">{escape(status)}</p>'

    prediction = session.prediction
    height, width = session.gray.shape
    items = [
        ("Model / Epoch", f"{checkpoint.record['title']} · E{checkpoint.record['epoch']}"),
        ("Resolution", f"{width} × {height} px"),
        ("Detections", str(len(prediction.boxes))),
        ("Threshold", f"{checkpoint.threshold:g}"),
        ("Inference", f"{prediction.milliseconds:.1f} ms"),
    ]
    if prediction.peak_mib is not None:
        items.append(("Peak VRAM (PyTorch)", f"{prediction.peak_mib:.0f} MiB"))

    details = ""
    if show_cam and session.explanation is not None:
        explanation = session.explanation
        if explanation.milliseconds is not None:
            items.append(("Grad-CAM", f"{explanation.milliseconds:.1f} ms"))
        message = escape(explanation.message)
        if explanation.heatmap is None:
            details = f'<p class="irstd-status-message">{message}</p>'
        else:
            details = f'<details class="irstd-cam-details"><summary>Grad-CAM details</summary><p>{message}</p></details>'

    return f'<div class="irstd-result-status" role="status">{metadata(items, results=True)}{details}</div>'


def build_app(registry, backend):
    def respond(action, path, model, alias, original, detection, binary_mask, probability_map, grad_cam, session):
        checkpoint = registry.select(model, alias)
        show_cam = "Grad-CAM" in checkpoint.architecture.views and grad_cam
        choices = checkpoint.architecture.views
        selected = (original, detection, binary_mask, probability_map, grad_cam)
        modes = [mode for mode, enabled in zip(VIEWS, selected, strict=True) if enabled and mode in choices]
        key = (path, model, alias)
        status = "Upload an image to begin."
        if action == "clear" or not path:
            session = None
        else:
            try:
                if session is None or session.key != key:
                    original, gray = read_image(path)
                    session = Session(key, original, gray)
                if action == "run":
                    session.prediction = backend.predict(session.gray, checkpoint)
                    session.explanation = None
                    session.rendered.clear()
                    session.export = write_box_export(session, checkpoint)
                height, width = session.gray.shape
                status = f"{width} × {height} px. Ready for detection."
                if session.prediction is not None and show_cam and session.explanation is None:
                    try:
                        session.explanation = backend.explain(session.gray, checkpoint, session.prediction)
                    except Exception:
                        logging.exception("Grad-CAM failed")
                        session.explanation = Explanation(None, None, "Grad-CAM could not be computed. See the local console.")
            except ValueError as error:
                session, status = None, str(error)
            except torch.OutOfMemoryError:
                session = None
                status = "Device memory was insufficient. Free GPU memory or relaunch with --device cpu."
            except Exception:
                logging.exception("Image detection failed")
                session, status = None, "Detection failed. Check the local console for details."

        images = render_views(session, modes)
        export = session.export if session else None
        return (session, runtime_metadata(checkpoint, backend.device_label), result_metadata(status, session, checkpoint, show_cam),
                *(gr.update(visible=view in choices) if action == "model" else gr.skip() for view in VIEWS),
                gr.update(value=export, visible=bool(export)),
                *(gr.update(visible=view in images) for view in VIEWS),
                *(images.get(view) for view in VIEWS))

    with gr.Blocks(title=TITLE, fill_width=True, analytics_enabled=False, delete_cache=(3600, 7200)) as app:
        session = gr.State(time_to_live=1800)
        with gr.Column(elem_id="irstd-app"):
            gr.HTML('<header class="irstd-heading"><h1>Image Detection</h1><span>IRSTD Research Demo · <a href="https://github.com/volodymyrmoisieiev/IRSTD-Research/tree/main">Source and licenses</a></span></header>')
            with gr.Row(elem_id="irstd-settings"):
                upload = gr.File(label="IR image", show_label=False, file_types=list(FILE_TYPES), type="filepath", height=72,
                                 elem_id="ir-image", elem_classes="irstd-card")
                with gr.Row(elem_id="irstd-selectors", elem_classes="irstd-card"):
                    model = gr.Dropdown([(title, key) for key, title in registry.models.items()], value=DEFAULT_MODEL,
                                        label="Model", elem_id="model-choice")
                    checkpoint = gr.Radio(["Best", "Final"], value="Best", label="Checkpoint",
                                          elem_id="checkpoint-choice")
                active = registry.select(DEFAULT_MODEL, "Best")
                threshold = gr.HTML(runtime_metadata(active, backend.device_label), elem_id="irstd-runtime",
                                    elem_classes="irstd-card")
            with gr.Row(elem_id="irstd-toolbar"):
                with gr.Row(elem_id="display-modes"):
                    gr.HTML("Display modes", elem_classes="irstd-toolbar-label")
                    modes = [gr.Checkbox(value=view in DEFAULT_VIEWS, label=view, container=False,
                                         elem_classes="irstd-chip") for view in VIEWS]
                with gr.Row(elem_id="irstd-actions"):
                    run = gr.Button("Run Detection", variant="primary", size="sm",
                                    elem_classes=["irstd-action", "irstd-primary"])
                    clear = gr.Button("Clear", size="sm", elem_classes="irstd-action")
                    export = gr.DownloadButton("Download boxes (JSON)", size="sm", visible=False,
                                               elem_classes="irstd-action")
            status = gr.HTML(result_metadata("Upload an image to begin.", None, active, False), elem_id="result-status")
            panels, pictures = [], []
            with gr.Row(elem_id="result-grid"):
                for index, view in enumerate(VIEWS):
                    with gr.Column(visible=False, elem_classes="result-panel", elem_id=f"view-{index}") as panel:
                        panels.append(panel)
                        pictures.append(gr.Image(label=view, interactive=False, format="png", height="100%",
                                                 buttons=["fullscreen", "download"], elem_classes="irstd-image"))
                        if view == "Probability Map":
                            gr.HTML(PROBABILITY_LEGEND)

        inputs = [upload, model, checkpoint, *modes, session]
        outputs = [session, threshold, status, *modes, export, *panels, *pictures]
        events = dict(concurrency_id="image-inference", concurrency_limit=1)

        def reset(*values):
            return (*respond("clear", *values), None)

        gr.on([upload.upload, upload.clear, checkpoint.input, *(mode.input for mode in modes)], partial(respond, "refresh"),
              inputs, outputs, api_visibility="private", trigger_mode="always_last", show_progress="minimal", **events)
        model.input(partial(respond, "model"), inputs, outputs, api_visibility="private", trigger_mode="always_last",
                    show_progress="hidden", **events)
        run.click(partial(respond, "run"), inputs, outputs, api_name="detect", **events)
        clear.click(reset, inputs, [*outputs, upload], api_visibility="private", show_progress="hidden", **events)

    return app.queue(max_size=16, api_open=False)


def render_views(session, modes):
    if session is None:
        return {}
    images = {"Original": session.original} if "Original" in modes else {}
    prediction = session.prediction
    if prediction is None:
        return images
    factories = {
        "Detection": lambda: detection_view(session.original, prediction),
        "Binary Mask": lambda: prediction.mask.astype(np.uint8) * 255,
        "Probability Map": lambda: colorize(prediction.probabilities, cv2.COLORMAP_VIRIDIS),
    }
    if session.explanation is not None and session.explanation.heatmap is not None:
        factories["Grad-CAM"] = lambda: grad_cam_view(session.original, session.explanation.heatmap)
    for view in modes:
        if view in factories:
            if view not in session.rendered:
                session.rendered[view] = factories[view]()
            images[view] = session.rendered[view]
    return images


def main():
    parser = argparse.ArgumentParser(description=TITLE)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    registry = ModelRegistry()
    backend = ImageInference(registry, args.device)
    app = build_app(registry, backend)
    theme = gr.themes.Default(
        primary_hue="neutral", secondary_hue="neutral",
        font=("system-ui", "sans-serif"), font_mono=("Consolas", "monospace"),
    ).set(
        block_radius="14px", block_padding="8px", input_radius="9px", input_padding="6px 8px",
        button_small_radius="9px", checkbox_label_padding="4px 7px", layout_gap="8px",
        color_accent="#111111", color_accent_soft="#F1F1F1", color_accent_soft_dark="#292929",
        border_color_accent="#575757", border_color_accent_dark="#D9D9D9",
        input_border_color_focus="*border_color_accent", input_border_color_focus_dark="*border_color_accent",
        input_shadow_focus="0 0 0 2px #D9D9D9", input_shadow_focus_dark="0 0 0 2px #6B6B6B",
        checkbox_border_color_focus="*border_color_accent", checkbox_border_color_focus_dark="*border_color_accent",
        button_primary_background_fill="*color_accent", button_primary_background_fill_dark="*color_accent",
        button_primary_text_color="#F4F4F4", button_primary_text_color_dark="#111111",
        button_primary_background_fill_hover="#333333", button_primary_background_fill_hover_dark="#D9D9D9",
        button_secondary_background_fill="#E8E8E8", button_secondary_background_fill_dark="#303030",
        button_secondary_text_color="#111111", button_secondary_text_color_dark="#F4F4F4",
        button_secondary_background_fill_hover="#D9D9D9", button_secondary_background_fill_hover_dark="#454545",
    )
    app.launch(server_name="127.0.0.1", server_port=args.port, share=False, theme=theme,
               css_paths=CSS_PATH, js=ENGLISH_LOCALE, max_file_size="40mb", enable_monitoring=False)


if __name__ == "__main__":
    main()
