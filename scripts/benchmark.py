"""Measure start-up and per-photo time of the app in headless Chrome and write docs/benchmark.json.

Run:  python scripts/benchmark.py            (uses the local files, no internet needed)
The numbers describe THIS machine. For a phone, open the app and read the line
"Checked on this device in X s" that appears under every score.
"""
import functools, http.server, io, json, platform, socketserver, statistics as st, threading, time
from pathlib import Path
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
RUNS = 8


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a, **k):
        pass


def make_image(path, w, h, seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    a = np.stack([xx / w * 255, yy / h * 255, (xx + yy) / (w + h) * 255], -1)
    a = np.clip(a + rng.normal(0, 8, a.shape), 0, 255).astype("uint8")
    Image.fromarray(a).save(path, "JPEG", quality=90)
    return path.stat().st_size


def main():
    socketserver.TCPServer.allow_reuse_address = True
    srv = socketserver.TCPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(ROOT)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v2/"
    tmp = ROOT / "docs" / "_bench"; tmp.mkdir(parents=True, exist_ok=True)
    sizes = {"640x480": (640, 480), "1600x1200": (1600, 1200), "4000x3000 (phone camera)": (4000, 3000)}
    out = {"machine": {"cpu_cores": __import__("os").cpu_count(), "platform": platform.platform(), "note": "headless Chrome, single-threaded WebAssembly"}, "photo": {}}
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--no-sandbox", "--enable-precise-memory-info"])
        ctx = b.new_context(viewport={"width": 1280, "height": 900}); pg = ctx.new_page()
        t = time.time(); pg.goto(url); pg.evaluate("window.__mz.ready()"); out["first_start_s"] = round(time.time() - t, 2)
        t = time.time(); pg.reload(); pg.evaluate("window.__mz.ready()"); out["start_with_saved_model_s"] = round(time.time() - t, 2)
        for name, (w, h) in sizes.items():
            f = tmp / f"{w}x{h}.jpg"; kb = make_image(f, w, h, 1) / 1024
            ts = []
            for _ in range(RUNS):
                pg.evaluate("document.querySelector('#p-result').hidden = true")
                pg.set_input_files("#file", str(f))
                pg.wait_for_function("!document.querySelector('#p-result').hidden && document.querySelector('#timing').innerText.length > 0", timeout=180000)
                ms = float(pg.inner_text("#timing").split(" in ")[1].split(" s")[0]) * 1000
                ts.append(ms)
            ts = ts[1:]  # first run warms the engine
            out["photo"][name] = {"file_kb": round(kb), "runs": len(ts), "median_s": round(st.median(ts) / 1000, 2), "min_s": round(min(ts) / 1000, 2), "max_s": round(max(ts) / 1000, 2)}
        mem = pg.evaluate("performance.memory ? Math.round(performance.memory.usedJSHeapSize/1e6) : null")
        out["js_heap_mb_after_runs"] = mem
        b.close()
    out["download"] = {
        "photo_model_mb": round(sum(q.stat().st_size for q in (ROOT / "model").glob("model.onnx.part*")) / 1e6, 1),
        "face_models_mb": round(sum(q.stat().st_size for q in (ROOT / "v2" / "faces").glob("*")) / 1e6, 1),
        "runtime_mb": round(sum(q.stat().st_size for q in (ROOT / "ort").glob("*")) / 1e6, 1),
    }
    for q in tmp.glob("*"): q.unlink()
    tmp.rmdir()
    (ROOT / "docs" / "benchmark.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
