"""Arabic GPT Studio — local web UI server.

Run:  python app.py
Then: http://127.0.0.1:7860
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path


def _utf8_console() -> None:
    """Keep Arabic log lines from crashing on legacy Windows code pages."""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001
            pass


_utf8_console()

from flask import (
    Flask, Response, jsonify, request, send_from_directory, stream_with_context,
)

from engine import (
    APP_DIR, ChatEngine, TokenizerRejected, EXPECTED_TOKENIZER_SHA256,
)

app = Flask(__name__, static_folder=str(APP_DIR / "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024
try:
    app.json.ensure_ascii = False  # readable Arabic in API responses
except Exception:  # noqa: BLE001
    pass

engine = ChatEngine(APP_DIR)
_start_lock = threading.Lock()
_started = False


def ensure_loading(tokenizer_path: str | None = None) -> None:
    global _started
    with _start_lock:
        if _started:
            return
        _started = True
    t = threading.Thread(target=engine.load, kwargs={"tokenizer_path": tokenizer_path}, daemon=True)
    t.start()


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def api_error(message: str, code: str = "error", status: int = 400, **extra):
    payload = {"error": message, "code": code, **extra}
    return jsonify(payload), status


@app.before_request
def _ensure_started():
    if request.path.startswith("/api/") or request.path == "/":
        ensure_loading()


@app.after_request
def _headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    if request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return resp


# ---------------------------------------------------------------------- pages
@app.get("/")
def index():
    return send_from_directory(str(APP_DIR / "static"), "index.html")


@app.get("/favicon.ico")
def favicon():
    return send_from_directory(str(APP_DIR / "static"), "favicon.svg", mimetype="image/svg+xml")


# ----------------------------------------------------------------------- api
@app.get("/api/status")
def api_status():
    return jsonify(engine.status())


@app.get("/api/health")
def api_health():
    return jsonify({"ok": True, "state": engine.state, "time": time.time()})


@app.post("/api/chat")
def api_chat():
    if engine.state == "loading" or engine.state == "starting":
        return api_error("النموذج ما زال قيد التحميل. انتظر لحظات ثم أعد المحاولة.",
                         "model_loading", 409)
    if engine.state == "error":
        return api_error("تعذّر تحميل النموذج: " + (engine.error or "خطأ غير معروف"),
                         "model_error", 500)
    if engine.tokenizer is None:
        return api_error(
            "مُرمِّز النموذج (tokenizer.json) غير موجود بعد. أضفه من لوحة الإعداد.",
            "tokenizer_missing", 409,
            expected_sha256=EXPECTED_TOKENIZER_SHA256,
        )
    if engine.generation_lock.locked():
        return api_error("هناك عملية توليد جارية بالفعل. أوقفها أولًا ثم أعد المحاولة.",
                         "busy", 409)

    body = request.get_json(silent=True) or {}
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return api_error("قائمة الرسائل مطلوبة.", "bad_messages", 400)
    if len(messages) > 80:
        messages = messages[-80:]
    cleaned = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = m.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip():
            continue
        if len(content) > 24000:
            content = content[-24000:]
        cleaned.append({"role": role, "content": content})
    if not cleaned or cleaned[-1]["role"] != "user":
        return api_error("آخر رسالة يجب أن تكون من المستخدم.", "bad_messages", 400)

    mode = body.get("mode") if body.get("mode") in ("chat", "complete", "qa") else "chat"
    system = body.get("system") or ""
    params = body.get("params") or {}
    if not isinstance(params, dict):
        params = {}

    def stream():
        if not engine.try_begin():
            yield sse("error", {"message": "النموذج مشغول بمحادثة أخرى.", "code": "busy"})
            return
        finished = False
        try:
            for ev in engine.generate(cleaned, mode=mode, system=str(system), params=params):
                if ev["type"] == "done":
                    finished = True
                yield sse(ev["type"], ev)
        except GeneratorExit:
            engine.request_stop()
            raise
        except Exception as exc:  # noqa: BLE001
            yield sse("error", {"message": str(exc), "code": "generation_error"})
        finally:
            if not finished:
                engine.request_stop()
            engine.end()

    resp = Response(stream_with_context(stream()), mimetype="text/event-stream")
    resp.headers["Cache-Control"] = "no-cache, no-transform"
    resp.headers["X-Accel-Buffering"] = "no"
    resp.headers["Connection"] = "keep-alive"
    return resp


@app.post("/api/stop")
def api_stop():
    return jsonify({"stopped": engine.request_stop()})


@app.post("/api/tokenizer")
def api_tokenizer():
    force = request.args.get("force") == "1" or str(request.form.get("force", "")).lower() in (
        "1", "true", "yes",
    )
    try:
        if "file" in request.files:
            f = request.files["file"]
            data = f.read()
            if not data:
                return api_error("الملف فارغ.", "tokenizer_invalid", 400)
            info = engine.load_tokenizer_bytes(data, filename=f.filename or "tokenizer.json", force=force)
        else:
            body = request.get_json(silent=True) or {}
            path = (body.get("path") or "").strip().strip('"')
            if not path:
                return api_error("أرسل ملف tokenizer.json أو مسار الملف.", "tokenizer_invalid", 400)
            p = Path(path).expanduser()
            if not p.is_file():
                return api_error(f"الملف غير موجود: {p}", "tokenizer_invalid", 400)
            info = engine.load_tokenizer_file(p, force=force)
        return jsonify({"ok": True, "tokenizer": info})
    except TokenizerRejected as exc:
        return api_error(
            exc.message,
            "tokenizer_mismatch" if exc.expected else "tokenizer_invalid",
            422,
            expected_sha256=exc.expected or EXPECTED_TOKENIZER_SHA256,
            actual_sha256=exc.actual,
            can_force=bool(exc.expected),
        )
    except RuntimeError as exc:
        return api_error(str(exc), "busy", 409)
    except Exception as exc:  # noqa: BLE001
        return api_error(f"تعذّر تحميل المُرمِّز: {exc}", "tokenizer_invalid", 400)


@app.post("/api/tokenizer/auto")
def api_tokenizer_auto():
    try:
        info = engine.auto_tokenizer()
        return jsonify({"ok": True, "tokenizer": info})
    except FileNotFoundError as exc:
        return api_error(str(exc), "tokenizer_not_found", 404)
    except TokenizerRejected as exc:
        return api_error(exc.message, "tokenizer_invalid", 422)
    except RuntimeError as exc:
        return api_error(str(exc), "busy", 409)
    except Exception as exc:  # noqa: BLE001
        return api_error(str(exc), "tokenizer_invalid", 400)


@app.get("/api/tokenizer/example")
def api_tokenizer_example():
    """Small hint payload for the onboarding panel."""
    return jsonify({
        "expected_sha256": EXPECTED_TOKENIZER_SHA256,
        "sources": [
            "models/tokenizer.json داخل المستودع",
            "MyDrive/Arabic_GPT_Runs/main_20261206_2101/arabic_gpt_export.zip",
            "…/arabic_gpt_work/artifacts/tokenizer.json",
        ],
        "note": "ضع الملف في مجلد models/ باسم tokenizer.json، أو ارفعه من الواجهة.",
    })


@app.errorhandler(413)
def too_large(_e):
    return api_error("حجم الملف كبير جدًا (الحد 32MB).", "too_large", 413)


@app.errorhandler(404)
def not_found(e):
    if request.path.startswith("/api/"):
        return api_error("المسار غير موجود.", "not_found", 404)
    return e


# ---------------------------------------------------------------------- main
def _port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def _choose_port(host: str, start: int) -> int:
    for port in range(start, start + 30):
        if _port_free(host, port):
            return port
    raise SystemExit(f"No free port in range {start}-{start + 29}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Arabic GPT Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    if args.model:
        engine.model_path = Path(args.model).expanduser().resolve()

    port = _choose_port(args.host, args.port)
    url = f"http://{args.host}:{port}"
    ensure_loading(args.tokenizer)
    if not args.no_open:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    print("=" * 62, flush=True)
    print("  Arabic GPT Studio  —  مساحة المحادثة العربية", flush=True)
    print(f"  {url}", flush=True)
    print("  النموذج: models/model_final_main.pt  |  الجهاز: CPU", flush=True)
    print("  للإيقاف: Ctrl+C", flush=True)
    print("=" * 62, flush=True)
    app.run(host=args.host, port=port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
