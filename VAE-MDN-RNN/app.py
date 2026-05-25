from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file

from world_model import CarWorldModelRuntime


BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__, static_folder="static", template_folder="templates")
runtime = CarWorldModelRuntime(BASE_DIR)
runtime.start()


@app.get("/")
def index():
    return render_template("index.html")

@app.get("/assets-img/<path:filename>")
def assets_img(filename: str):
    safe_name = Path(filename).name
    target = BASE_DIR / "assets" / "imgs" / safe_name
    return send_file(target, mimetype="image/gif", max_age=0)


@app.get("/api/state")
def state():
    return jsonify(runtime.get_snapshot())


@app.post("/api/play")
def play():
    runtime.play()
    return jsonify({"ok": True, "paused": False})


@app.post("/api/pause")
def pause():
    runtime.pause()
    return jsonify({"ok": True, "paused": True})


@app.post("/api/reset")
def reset():
    runtime.reset()
    return jsonify({"ok": True})


@app.post("/api/config")
def config():
    payload = request.get_json(silent=True) or {}
    if "temperature" in payload:
        runtime.set_temperature(float(payload["temperature"]))
    if "fps" in payload:
        runtime.set_fps(float(payload["fps"]))
    return jsonify({"ok": True, "state": runtime.get_snapshot()})


if __name__ == "__main__":
    port = int(os.environ.get("WM_PORT", "8010"))
    app.run(host="127.0.0.1", port=port, debug=False)
