import argparse
import json
import re
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

from .registry import OUTPUTS, VIEWS
from .smoke import TRAIN_IMAGES


VIEWPORTS = ((1366, 768), (1536, 864), (1920, 1080))
VISIBLE_PANELS = """
() => [...document.querySelectorAll('#result-grid .result-panel')]
        .filter(panel => panel.getClientRects().length)
        .map(panel => panel.id).join(',')
"""


def wait_panels(page, mask):
    ids = ",".join(f"view-{index}" for index in range(len(VIEWS)) if mask & (1 << index))
    page.wait_for_function(f"expected => ({VISIBLE_PANELS})() === expected", arg=ids)


def check_width(page):
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def viewport_metrics(page):
    return page.evaluate("""() => {
        const rect = id => document.getElementById(id).getBoundingClientRect();
        const settings = rect('irstd-settings');
        return {
            width: innerWidth, height: innerHeight,
            pageHeight: document.documentElement.scrollHeight,
            settings: [settings.left, settings.top, settings.width, settings.height],
            toolbar: rect('irstd-toolbar').top,
            resultsTop: rect('result-grid').top,
            resultsBottom: rect('result-grid').bottom,
            panels: [...document.querySelectorAll('#result-grid .result-panel')].map(panel => {
                const {top, width, height} = panel.getBoundingClientRect();
                return {top, width, height, overflow: panel.scrollHeight > panel.clientHeight + 1};
            }),
        };
    }""")


def check_desktop(page, count, zoom=1):
    check_width(page)
    rect = viewport_metrics(page)
    left, _, width, _ = rect["settings"]
    assert 15 <= left <= 25 and abs(rect["width"] - width - 2 * left) <= 2, rect
    assert rect["pageHeight"] <= rect["height"] + 1 and rect["resultsBottom"] <= rect["height"] + 1, rect
    assert len(rect["panels"]) == count and not any(panel["overflow"] for panel in rect["panels"]), rect
    if count == 1:
        assert abs(rect["panels"][0]["width"] - width) <= 2, rect
    if count:
        tops = [round(panel["top"]) for panel in rect["panels"]]
        expected = {1: [1], 2: [2], 3: [3], 4: [2, 2], 5: [3, 2]}[count]
        assert [tops.count(row) for row in sorted(set(tops))] == expected, rect
        assert all(panel["height"] * zoom >= 160 for panel in rect["panels"]), rect
    return rect


def wait_for_images(page, count):
    page.wait_for_function("""count => {
        const images = [...document.querySelectorAll('#result-grid .irstd-image img')];
        return images.length === count && images.every(image => image.complete && image.naturalWidth > 0);
    }""", arg=count)
    fits = page.locator("#result-grid .irstd-image img").evaluate_all("""images => images.map(image => {
        const box = image.getBoundingClientRect();
        const frame = image.closest('.irstd-image').getBoundingClientRect();
        const scale = Math.min(box.width / image.naturalWidth, box.height / image.naturalHeight);
        const padX = (box.width - image.naturalWidth * scale) / 2;
        const padY = (box.height - image.naturalHeight * scale) / 2;
        const style = getComputedStyle(image);
        return style.objectFit === 'contain' && style.objectPosition === '50% 50%' && scale > 0 &&
            box.left + padX >= frame.left - 1 && box.right - padX <= frame.right + 1 &&
            box.top + padY >= frame.top - 1 && box.bottom - padY <= frame.bottom + 1;
    })""")
    assert all(fits), fits


def field(section, label):
    return section.get_by_text(label, exact=True).locator("xpath=following-sibling::dd")


def capture_layouts(browser, url, directory):
    measurements = {}
    for scheme in ("light", "dark"):
        for width, height in VIEWPORTS:
            page = browser.new_page(viewport={"width": width, "height": height}, locale="ru-RU", color_scheme=scheme)
            page.goto(url, wait_until="domcontentloaded")
            expect(page.get_by_role("heading", name="Image Detection", exact=True)).to_be_visible()
            expect(page.get_by_role("button", name="Click to upload or drop files")).to_be_visible()
            expect(page.locator("#ir-image [data-testid='block-label']")).to_be_hidden()
            upload_caption = page.locator("#ir-image [data-testid='upload-text']").evaluate(
                "element => getComputedStyle(element, '::after').content"
            )
            assert upload_caption == '"Drop an IR image or click to upload"', upload_caption
            expect(page.locator("footer")).to_contain_text("Settings")
            colors = page.locator("#result-status").evaluate("e => getComputedStyle(e).backgroundColor.match(/\\d+/g).map(Number)")
            assert (sum(colors[:3]) < 384) == (scheme == "dark"), colors
            label = f"{width}x{height}" + ("-dark" if scheme == "dark" else "")
            states = {}
            for stage, count in (("empty", 0), ("upload", 1), ("all-modes", 5)):
                if stage == "upload":
                    page.locator("#ir-image input[type=file]").set_input_files(TRAIN_IMAGES / "00023124.png")
                    wait_panels(page, 1)
                    expect(page.locator("#ir-image").get_by_role("button", name="Clear")).to_be_visible()
                    expect(page.locator("#view-0").get_by_role("button", name="Fullscreen")).to_be_visible()
                if stage == "all-modes":
                    page.get_by_role("button", name="Run Detection").click()
                    wait_panels(page, 3)
                    for view in VIEWS[2:]:
                        page.locator("#display-modes").get_by_role("checkbox", name=view, exact=True).check()
                    wait_panels(page, 31)
                wait_for_images(page, count)
                states[stage] = check_desktop(page, count)
                page.evaluate("window.scrollTo(0, 0)")
                page.screenshot(path=directory / f"{label}-{stage}.png", animations="disabled")
            if scheme == "light":
                page.screenshot(path=directory / f"{label}-all-modes-full.png", full_page=True, animations="disabled")
            assert all(state["settings"] == states["empty"]["settings"] for state in states.values()), states
            assert all(state["toolbar"] == states["empty"]["toolbar"] for state in states.values()), states
            measurements[label] = states
            page.close()
    (directory / "layout-metrics.json").write_text(json.dumps(measurements, indent=2), encoding="utf-8")


def run_zoom_checks(url):
    directory = OUTPUTS / "ui-refinement" / "after"
    directory.mkdir(parents=True, exist_ok=True)
    measurements = {}
    with sync_playwright() as playwright, TemporaryDirectory(dir=directory.parent) as profile:
        context = playwright.chromium.launch_persistent_context(
            profile, channel="chrome", headless=True, no_viewport=True,
            args=["--window-size=1384,864", "--force-device-scale-factor=1"],
        )
        try:
            settings = context.pages[0]
            settings.goto("chrome://settings/appearance", wait_until="domcontentloaded")
            zoom = settings.locator("#zoomLevel")
            for factor in (0.8, 1, 1.25, 1.5):
                zoom.select_option(value=str(factor))
                page = context.new_page()
                page.goto(url, wait_until="domcontentloaded")
                page.wait_for_function("zoom => Math.abs(devicePixelRatio - zoom) < 0.01", arg=factor)
                page.locator("#ir-image input[type=file]").set_input_files(TRAIN_IMAGES / "00023124.png")
                wait_panels(page, 1)
                page.get_by_role("button", name="Run Detection").click()
                wait_panels(page, 3)
                for view in VIEWS[2:]:
                    page.locator("#display-modes").get_by_role("checkbox", name=view, exact=True).check()
                wait_panels(page, 31)
                wait_for_images(page, 5)
                check_width(page)
                metrics = viewport_metrics(page)
                assert not any(panel["overflow"] for panel in metrics["panels"]), metrics
                if factor <= 1.25:
                    check_desktop(page, 5, zoom=factor)
                percent = round(factor * 100)
                measurements[percent] = metrics
                page.evaluate("window.scrollTo(0, 0)")
                page.screenshot(path=directory / f"1366x768-zoom-{percent}.png", full_page=True, animations="disabled")
                page.close()
        finally:
            context.close()
    (directory / "zoom-metrics.json").write_text(json.dumps(measurements, indent=2), encoding="utf-8")
    print("Native Chrome zoom passed at 80%, 100%, 125%, and 150%.")


def run_browser(url, channel):
    directory = OUTPUTS / "ui-refinement" / "after"
    directory.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=channel, headless=True)
        page = browser.new_page(viewport={"width": 1366, "height": 768}, locale="en-US")
        console_errors = []
        page.on("pageerror", lambda error: console_errors.append(str(error)))
        page.on("console", lambda message: console_errors.append(message.text) if message.type == "error" else None)
        page.goto(url, wait_until="domcontentloaded")
        expect(page.get_by_role("heading", name="Image Detection", exact=True)).to_be_visible()
        expect(page.get_by_text("Video Detection", exact=True)).to_have_count(0)
        upload = page.locator("#ir-image input[type=file]")
        clear = page.get_by_text("Clear", exact=True)
        status = page.locator("#result-status")
        threshold = field(page.locator("#irstd-runtime"), "Calibrated threshold")
        group = page.locator("#display-modes")
        toggles = [group.get_by_role("checkbox", name=view, exact=True) for view in VIEWS]
        expect(threshold).to_have_text(re.compile(r"^0\.95.*Epoch 12"))
        expect(toggles[0]).to_be_checked()
        expect(toggles[1]).to_be_checked()
        upload.set_input_files(TRAIN_IMAGES / "00023124.png")
        expect(status).to_have_text("992 × 742 px. Ready for detection.")
        wait_panels(page, 1)
        grid = page.locator("#result-grid")
        original = page.locator("#view-0")
        detection = page.locator("#view-1")
        assert original.bounding_box()["width"] >= grid.bounding_box()["width"] - 2
        wait_for_images(page, 1)
        check_desktop(page, 1)
        page.get_by_role("button", name="Run Detection").click()
        expect(field(status, "Detections")).to_have_text("1", timeout=45000)
        expect(field(status, "Model / Epoch")).to_contain_text("E12")
        wait_panels(page, 3)
        one, two = original.bounding_box(), detection.bounding_box()
        assert abs(one["y"] - two["y"]) <= 2 and one["x"] + one["width"] <= two["x"]
        check_width(page)
        inference_latency = field(status, "Inference").inner_text()

        with page.expect_download() as download:
            page.get_by_text("Download boxes (JSON)", exact=True).click()
        boxes = json.loads(download.value.path().read_text(encoding="utf-8"))
        assert boxes["checkpoint"] == "segformer_imagenet-e12"
        assert len(boxes["detections"]) == 1 and "confidence" not in boxes["detections"][0]
        assert (boxes["width"], boxes["height"]) == (992, 742)

        original_button = original.get_by_role("button", name=re.compile("full.?screen", re.I))
        original_button.click()
        page.keyboard.press("Escape")
        with page.expect_download() as download:
            detection.locator("a[download]").click()
        assert download.value.suggested_filename.lower().endswith(".png")

        toggles[0].uncheck()
        wait_panels(page, 2)
        toggles[1].uncheck()
        wait_panels(page, 0)
        previous = 0
        cam_status = None
        for step in range(1, 32):
            mask = step ^ (step >> 1)
            changed = (previous ^ mask).bit_length() - 1
            toggles[changed].set_checked(bool(mask & (1 << changed)))
            wait_panels(page, mask)
            assert field(status, "Inference").inner_text() == inference_latency
            check_desktop(page, mask.bit_count())
            if mask & 16:
                cam = field(status, "Grad-CAM").inner_text()
                assert cam_status is None or cam_status == cam, cam
                cam_status = cam
            previous = mask

        for toggle in toggles:
            toggle.check()
        wait_panels(page, 31)
        wait_for_images(page, 5)
        details = status.get_by_text("Grad-CAM details", exact=True)
        details.click()
        expect(status.get_by_text(re.compile("mean foreground logit"))).to_be_visible()
        details.click()
        page.set_viewport_size({"width": 390, "height": 844})
        check_width(page)
        mobile_panels = [page.locator(f"#view-{index}").bounding_box() for index in range(5)]
        assert all(first["y"] + first["height"] <= second["y"] for first, second in zip(mobile_panels, mobile_panels[1:]))
        page.screenshot(path=directory / "390x844-mobile.png", full_page=True)
        page.set_viewport_size({"width": 1366, "height": 768})

        page.locator("#model-choice input").click()
        page.get_by_role("option", name="YOLO26n-P2 COCO Fine-Tuning", exact=True).click()
        expect(threshold).to_have_text(re.compile(r"^0\.25.*Epoch 8"))
        expect(toggles[2]).to_have_count(0)
        expect(toggles[3]).to_have_count(0)
        expect(status).to_have_text("992 × 742 px. Ready for detection.")
        wait_panels(page, 1)
        page.locator("#checkpoint-choice").get_by_role("radio", name="Final").check()
        expect(threshold).to_have_text(re.compile(r"^0\.3 .*Epoch 12"))

        clear.click()
        expect(status).to_have_text("Upload an image to begin.")
        wait_panels(page, 0)
        upload.set_input_files(TRAIN_IMAGES / "00000009.png")
        expect(status).to_have_text("720 × 480 px. Ready for detection.")
        page.get_by_role("button", name="Run Detection").click()
        expect(field(status, "Model / Epoch")).to_contain_text("E12", timeout=45000)
        expect(field(status, "Detections")).to_have_text("1")
        wait_panels(page, 19)
        page.locator("#checkpoint-choice").get_by_role("radio", name="Best").check()
        expect(status).to_have_text("720 × 480 px. Ready for detection.")
        expect(page.get_by_text("Download boxes (JSON)", exact=True)).to_have_count(0)
        wait_panels(page, 1)
        clear.click()
        expect(status).to_have_text("Upload an image to begin.")
        upload.set_input_files(OUTPUTS / "smoke" / "thermal16.png")
        expect(status.locator(".irstd-status-message")).to_have_text(re.compile(r"^High-bit-depth thermal images are unsupported"))
        wait_panels(page, 0)
        assert not console_errors, console_errors
        print("Browser QA passed: 32 display combinations, downloads, fullscreen, desktop/mobile layout, model and checkpoint switches, clear/reupload, and 16-bit rejection.")
        page.close()
        capture_layouts(browser, url, directory)
        print("Desktop matrix passed: three viewport sizes, initial/upload/inference states, light and dark themes.")
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--channel", default="msedge")
    parser.add_argument("--zoom", action="store_true", help="Also run native page-zoom checks in Chrome.")
    args = parser.parse_args()
    run_browser(args.url, args.channel)
    if args.zoom:
        run_zoom_checks(args.url)
