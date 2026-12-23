"""Local Web UI for the LoopMoE s10 Dispatcher (offline, no external deps).

Endpoints:
  GET  /             portfolio chat UI (single self-contained HTML page)
  GET  /api/status   live model/system status + measured benchmark summary
  POST /api/chat     {"message": "...", "max_new_tokens": 256} -> routed answer

Usage: python scripts/serve_ui.py --port 7860
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopmoe.dispatcher import Dispatcher, route_instruction  # noqa: E402
from loopmoe.portfolio_webui import PORTFOLIO_HTML  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402

BENCHMARKS = {
    "dispatcher_official": "343/360 = 95.3%",
    "core_official": "338/360 = 93.9%",
    "bbh_4_tasks": "1000/1000 = 100%",
    "passkey_2k_8k": "9/9 dispatcher · 32/36 standalone (88.9%)",
    "search_tools": "19/20 standalone calls · 17/20 dispatcher calls, 16/20 answers",
    "calc_logic_45": "43/45 = 95.6% (greedy & ToT=4)",
    "runpy_30": "30/30 = 100% (knights 12/12)",
    "gsm8k_200": "7.5% (previous core; 0/20 new micro)",
    "mbpp_30": "0/30 (limit)",
}
KNOWLEDGE_DOCS = 22_393_495


class UIState:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.lock = threading.Lock()
        self.device = args.device
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = BPETokenizer.load(args.tokenizer)
        self.disp = Dispatcher(core_ckpt=args.core, tool_ckpt=args.tool, device=self.device,
                               tokenizer=self.tok, tot_samples=args.tot)
        # load both checkpoints now so status reports real params/VRAM
        self.core = self.disp._get("core")
        self.tool = self.disp._get("tool")
        self.params_total = int(self.core.num_parameters()) if hasattr(self.core, "num_parameters") else 0
        self.params_active = int(self.core.num_active_parameters()) if hasattr(self.core, "num_active_parameters") else 0
        self.adapters = list(getattr(self.tool.cfg, "lora_names", ()) or ())
        self.started = time.time()
        self.requests = 0

    def vram_mb(self):
        if self.device != "cuda":
            return 0
        try:
            return int(torch.cuda.memory_reserved() / 2**20)
        except Exception:
            return 0

    def status(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "device": self.device,
            "params_total": self.params_total,
            "params_active": self.params_active,
            "adapters": self.adapters,
            "vram_mb": self.vram_mb(),
            "uptime_s": round(time.time() - self.started, 1),
            "requests": self.requests,
            "benchmarks": BENCHMARKS,
            "knowledge_docs": KNOWLEDGE_DOCS,
            "core_checkpoint": str(self.args.core),
            "tool_checkpoint": str(self.args.tool),
        }

    def chat(self, message: str, max_new_tokens: int = 256) -> Dict[str, Any]:
        with self.lock:
            self.requests += 1
            t0 = time.time()
            dec = route_instruction(message, self.tok)
            res = self.disp.answer(message, max_new_tokens=max_new_tokens, decision=dec)
            elapsed = time.time() - t0
        trace = res.get("trace") or {}
        return {
            "answer": res.get("answer", ""),
            "text": res.get("text", ""),
            "route": {"model_key": dec.model_key, "lora": dec.lora, "mode": dec.mode, "reason": dec.reason},
            "lora_used": res.get("lora_used"),
            "tool_calls": trace.get("tool_calls") or [],
            "vote": trace.get("tot", {}).get("vote") if isinstance(trace.get("tot"), dict) else trace.get("vote"),
            "elapsed_s": round(elapsed, 2),
            "vram_mb": self.vram_mb(),
        }


def make_handler(state: UIState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "LoopMoE-UI/1.0"

        def log_message(self, fmt, *args):
            if state.args.verbose:
                sys.stderr.write("[ui] " + (fmt % args) + "\n")

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _json(self, code: int, obj: Dict[str, Any]):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(200, PORTFOLIO_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/status":
                self._json(200, state.status())
            elif path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path != "/api/chat":
                self._json(404, {"error": "not found"})
                return
            try:
                n = int(self.headers.get("Content-Length", "0") or "0")
                if n <= 0 or n > 2 * 1024 * 1024:
                    raise ValueError("invalid request size")
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                msg = str(body.get("message", "")).strip()
                if not msg:
                    raise ValueError("message is required")
                max_new = max(16, min(1024, int(body.get("max_new_tokens", 256))))
                self._json(200, state.chat(msg, max_new))
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                if state.args.verbose:
                    traceback.print_exc()
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7899)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--core", default=str(ROOT / "checkpoints" / "s10_ntk_contpretrain_500m_sft2" / "latest.pt"))
    ap.add_argument("--tool", default=str(ROOT / "checkpoints" / "s10_ntk_500m_tools_la_lora_v3" / "latest.pt"))
    ap.add_argument("--tokenizer", default=str(ROOT / "data" / "tokenizer.json"))
    ap.add_argument("--tot", type=int, default=4)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    state = UIState(args)
    print(f"[ui] device={state.device} params={state.params_total:,} total / {state.params_active:,} active "
          f"adapters={state.adapters} vram={state.vram_mb()}MB", flush=True)
    ThreadingHTTPServer.allow_reuse_address = True
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"[ui] LoopMoE s10 portfolio UI: http://{args.host}:{args.port}/", flush=True)
    try:
        httpd.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\n[ui] shutting down", flush=True)
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
