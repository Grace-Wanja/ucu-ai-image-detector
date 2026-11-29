"""Shared fixtures: a local static server, a headless browser, and small synthetic test images."""
import functools
import http.server
import io
import socketserver
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def base_url():
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a, **k):
            pass
    handler = functools.partial(Quiet, directory=str(ROOT))
    socketserver.TCPServer.allow_reuse_address = True
    srv = socketserver.TCPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v2/"
    srv.shutdown()


@pytest.fixture(scope="session")
def browser():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--no-sandbox"])
        yield b
        b.close()


@pytest.fixture()
def page(browser, base_url):
    pg = browser.new_context(viewport={"width": 1280, "height": 900}).new_page()
    pg.goto(base_url)
    pg.evaluate("window.__mz.ready()")  # waits until the model is loaded
    yield pg
    pg.context.close()


def _jpeg(arr, quality=90):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


@pytest.fixture(scope="session")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("inputs")
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:480, 0:640]
    scene = np.stack([xx / 640 * 255, yy / 480 * 255, (xx + yy) / 1120 * 255], -1).astype("uint8")
    scene = np.clip(scene + rng.normal(0, 6, scene.shape), 0, 255).astype("uint8")
    out = {
        "normal": d / "normal.jpg",          # ordinary photo-sized image without a face
        "tiny": d / "tiny.jpg",              # smaller than the model's 224 pixel window
        "wide": d / "wide.jpg",              # extreme aspect ratio
        "png": d / "normal.png",
        "corrupt": d / "corrupt.jpg",        # bytes that are not an image, named like one
        "text": d / "notes.txt",             # not an image at all
        "huge": d / "huge.jpg",              # over the 25 MB limit
    }
    out["normal"].write_bytes(_jpeg(scene))
    out["tiny"].write_bytes(_jpeg(scene[:60, :80]))
    out["wide"].write_bytes(_jpeg(np.tile(scene[:40], (1, 6, 1))))
    Image.fromarray(scene).save(out["png"])
    out["corrupt"].write_bytes(b"this is not a jpeg" * 50)
    out["text"].write_text("hello")
    out["huge"].write_bytes(b"\xff\xd8" + b"0" * (26 * 1024 * 1024))
    return out
