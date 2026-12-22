"""Local OpenAI-compatible HTTP server + mini web playground for LoopMoE.

Endpoints
---------
* ``GET  /``                      mini web playground (single HTML page)
* ``GET  /health``                checkpoint / architecture / device info
* ``GET  /v1/models``             OpenAI-style model list
* ``POST /v1/chat/completions``   chat endpoint: runs the agent loop (tools, FSM-guided
                                  decoding, optional majority vote / best-of-N)
* ``POST /v1/completions``        plain completion (no tools, no agent loop)

The ``loopmoe`` object on a chat request overrides agent settings::

    {"messages": [{"role": "user", "content": "Compute 12 + 7."}],
     "loopmoe": {"tools": true, "guided": true, "self_consistency": 3,
                 "best_of_n": 1, "max_new_tokens": 200, "temperature": 0.0,
                 "seed": 0, "max_tool_steps": 3}}

Only the last user message is passed as the instruction to the agent.

Example::

    python scripts/serve.py --checkpoint checkpoints/sft/latest.pt --port 8000
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopmoe.agent import Agent, AgentConfig  # noqa: E402
from loopmoe.checkpoint import load_model  # noqa: E402
from loopmoe.sft import prompt_text  # noqa: E402
from loopmoe.tokenizer import BPETokenizer  # noqa: E402
from loopmoe.webui import PLAYGROUND_HTML  # noqa: E402

_AGENT_KEYS = set(AgentConfig.__dataclass_fields__.keys())
_BOOL_KEYS = {"use_tools", "guided"}


def _apply_agent_overrides(base: AgentConfig, raw: Any) -> AgentConfig:
    """Return a copy of ``base`` with values from a request's ``loopmoe`` object."""
    cfg = AgentConfig(**base.to_dict())
    if not isinstance(raw, dict):
        return cfg
    alias = {"tools": "use_tools"}
    for k, v in raw.items():
        key = alias.get(k, k)
        if key not in _AGENT_KEYS or v is None:
            continue
        cur = getattr(cfg, key)
        try:
            if isinstance(cur, bool):
                setattr(cfg, key, bool(v))
            elif isinstance(cur, int):
                setattr(cfg, key, int(v))
            elif isinstance(cur, float):
                setattr(cfg, key, float(v))
            else:
                setattr(cfg, key, v)
        except (TypeError, ValueError):
            continue
    cfg.max_tool_steps = max(0, int(cfg.max_tool_steps))
    cfg.max_new_tokens = max(1, int(cfg.max_new_tokens))
    cfg.tool_max_new_tokens = max(1, int(cfg.tool_max_new_tokens))
    cfg.self_consistency = max(0, int(cfg.self_consistency))
    cfg.best_of_n = max(1, int(cfg.best_of_n))
    return cfg


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict) and p.get("type") in (None, "text", "input_text"):
                t = p.get("text")
                if t is not None:
                    parts.append(str(t))
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _extract_instruction(messages: Any) -> str:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            text = _content_to_text(m.get("content")).strip()
            if text:
                return text
    raise ValueError("no non-empty user message found")


def _text_answer(text: str, answer: str, obs_override: bool) -> str:
    text = (text or "").strip()
    if obs_override:
        return f"#### {answer}" if answer.lstrip("-").replace(".", "", 1).isdigit() else f"Answer: {answer}"
    if not text:
        return (answer or "").strip()
    return text


class ServerState:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.lock = threading.Lock()
        self.device = args.device
        self.tokenizer = BPETokenizer.load(args.tokenizer)
        self.model, self.state = load_model(
            args.checkpoint,
            device=self.device,
            use_ema=not args.use_raw,
            n_loops=args.n_loops,
        )
        self.model_cfg = self.model.cfg
        self.model_id = args.model_id or ("loopmoe-" + Path(args.checkpoint).parent.name)
        self.params_total = int(self.model.num_parameters())
        self.params_active = int(self.model.num_active_parameters())
        self.started = time.time()
        self.requests = 0
        self.trace_log = Path(args.trace_log) if args.trace_log else None
        if self.trace_log is not None:
            self.trace_log.parent.mkdir(parents=True, exist_ok=True)
        self.verbose = bool(args.verbose)

    def base_config(self) -> AgentConfig:
        cfg = AgentConfig()
        cfg.use_tools = not self.args.no_tools
        cfg.guided = not self.args.no_guided
        return cfg

    def info(self) -> Dict[str, Any]:
        cfg = self.model_cfg
        return {
            "status": "ok",
            "model_id": self.model_id,
            "checkpoint": str(Path(self.args.checkpoint)),
            "checkpoint_name": Path(self.args.checkpoint).parent.name + "/" + Path(self.args.checkpoint).name,
            "step": int(self.state.get("step", 0) or 0),
            "kind": self.state.get("kind", self.state.get("stage", "")),
            "use_ema": (not self.args.use_raw) and bool(self.state.get("ema")),
            "device": str(self.device),
            "params_total": self.params_total,
            "params_active": self.params_active,
            "vocab_size": int(cfg.vocab_size),
            "d_model": int(cfg.d_model),
            "n_heads": int(cfg.n_heads),
            "n_layers_per_loop": int(cfg.n_layers_per_loop),
            "n_loops": int(cfg.n_loops),
            "n_experts": int(cfg.n_experts),
            "top_k": int(cfg.top_k),
            "n_shared": int(cfg.n_shared),
            "d_ff": int(cfg.d_ff),
            "max_seq_len": int(cfg.max_seq_len),
            "uptime_s": round(time.time() - self.started, 1),
            "requests": self.requests,
        }

    def log_trace(self, trace: Dict[str, Any], cfg: AgentConfig) -> None:
        if self.trace_log is None:
            return
        rec = {
            "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "trace": trace,
            "config": cfg.to_dict(),
        }
        try:
            with self.trace_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def chat(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        instruction = _extract_instruction(body.get("messages"))
        cfg = _apply_agent_overrides(self.base_config(), body.get("loopmoe"))
        if body.get("temperature") is not None:
            cfg.temperature = float(body["temperature"])
        if body.get("top_p") is not None:
            cfg.top_p = float(body["top_p"])
        if body.get("seed") is not None:
            cfg.seed = int(body["seed"])
        max_tokens = body.get("max_tokens")
        if max_tokens is None:
            max_tokens = body.get("max_completion_tokens")
        if max_tokens is not None:
            cfg.max_new_tokens = max(1, int(max_tokens))
        stream = bool(body.get("stream", False))
        with self.lock:
            self.requests += 1
            t0 = time.time()
            agent = Agent(self.model, self.tokenizer, cfg)
            trace = agent.run(instruction)
            elapsed = time.time() - t0
            self.log_trace(trace, cfg)
        prompt_kind = "tools" if cfg.use_tools else "plain"
        ctx = ""
        if trace.get("tool_calls"):
            tc = trace["tool_calls"][0]
            ctx = f"TOOL: {tc['tool']}({tc['arg']})\nOBSERVATION: {tc['observation']}"
        prompt_tokens = len(self.tokenizer.encode(prompt_text(instruction, prompt_kind, ctx)))
        completion_tokens = 0
        for st in trace.get("steps", []):
            if isinstance(st.get("text"), str):
                completion_tokens += len(self.tokenizer.encode(st["text"]))
        answer = str(trace.get("answer", ""))
        content = _text_answer(trace.get("final_text", ""), answer, bool(trace.get("observation_override")))
        created = int(time.time())
        cid = "chatcmpl-" + uuid.uuid4().hex[:20]
        finish = "stop" if trace.get("final_text") else "length"
        x_loopmoe = {
            "answer": answer,
            "answer_raw": trace.get("answer_raw", ""),
            "loops": trace.get("loops"),
            "guided": trace.get("guided"),
            "tool_calls": trace.get("tool_calls", []),
            "observation": trace.get("observation"),
            "observation_override": bool(trace.get("observation_override")),
            "vote": trace.get("vote"),
            "best_of_n": trace.get("best_of_n"),
            "trace": trace,
            "elapsed_s": round(elapsed, 3),
            "elapsed_ms": round(elapsed * 1000.0, 1),
            "config": cfg.to_dict(),
        }
        resp: Dict[str, Any] = {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": body.get("model") or self.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish,
                    "x_loopmoe": {
                        "answer": answer,
                        "answer_raw": trace.get("answer_raw", ""),
                        "tool_calls": trace.get("tool_calls", []),
                    },
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "x_loopmoe": x_loopmoe,
        }
        if stream:
            # Minimal SSE stream: one content chunk followed by the final chunk.
            resp["_sse"] = True
            resp["_stream_payload"] = content
        return 200, resp

    def complete(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        prompt = body.get("prompt")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt (non-empty string) is required")
        max_tokens = int(body.get("max_tokens") or 200)
        temperature = float(body.get("temperature") if body.get("temperature") is not None else 0.0)
        top_p = float(body.get("top_p") if body.get("top_p") is not None else 0.95)
        top_k = body.get("top_k")
        top_k = int(top_k) if top_k is not None else 50
        seed = body.get("seed")
        echo = bool(body.get("echo", False))
        tok = self.tokenizer
        max_seq = int(self.model_cfg.max_seq_len)
        prompt_ids = tok.encode(prompt)
        if len(prompt_ids) >= max_seq:
            prompt_ids = prompt_ids[-(max_seq - 1):]
        room = max_seq - len(prompt_ids)
        mnew = max(1, min(max_tokens, room))
        with self.lock:
            self.requests += 1
            t0 = time.time()
            device = next(self.model.parameters()).device
            ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            mask = torch.ones((1, len(prompt_ids)), dtype=torch.bool, device=device)
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seed) if seed is not None else 0)
            out_ids, out_mask = self.model.generate_batch(
                ids, attention_mask=mask, max_new_tokens=mnew, eos_id=tok.eos_id,
                pad_id=tok.pad_id if tok.pad_id is not None else 0,
                temperature=temperature, top_k=top_k if temperature > 0 else None,
                top_p=top_p if temperature > 0 else 1.0, generator=gen,
            )
            elapsed = time.time() - t0
        gen_ids: List[int] = []
        finished = False
        for tid, valid in zip(out_ids[0].tolist(), out_mask[0].tolist()):
            if not valid:
                break
            if tok.eos_id is not None and int(tid) == int(tok.eos_id):
                finished = True
                break
            gen_ids.append(int(tid))
        text = tok.decode(gen_ids)
        if echo:
            text = prompt + text
        cid = "cmpl-" + uuid.uuid4().hex[:20]
        return 200, {
            "id": cid,
            "object": "text_completion",
            "created": int(time.time()),
            "model": body.get("model") or self.model_id,
            "choices": [
                {"index": 0, "text": text, "logprobs": None, "finish_reason": "stop" if finished else "length"}
            ],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(gen_ids),
                "total_tokens": len(prompt_ids) + len(gen_ids),
            },
            "x_loopmoe": {"elapsed_s": round(elapsed, 3), "temperature": temperature},
        }


def _make_handler(state: ServerState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "LoopMoE/1.0"

        # ------------------------------------------------------------- helpers
        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002
            if state.verbose:
                sys.stderr.write("[serve] " + (fmt % args) + "\n")

        def _send(self, code: int, body: bytes, ctype: str, extra: Optional[Dict[str, str]] = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if extra:
                for k, v in extra.items():
                    self.send_header(k, v)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def _json(self, code: int, obj: Dict[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send(code, body, "application/json; charset=utf-8")

        def _error(self, code: int, message: str, etype: str = "invalid_request_error") -> None:
            self._json(code, {"error": {"message": str(message), "type": etype, "param": None, "code": None}})

        def _read_json(self) -> Dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length", "0") or "0")
            except ValueError:
                length = 0
            if length <= 0:
                raise ValueError("empty request body")
            if length > 4 * 1024 * 1024:
                raise ValueError("request body too large")
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as e:
                raise ValueError(f"invalid JSON: {e}") from e
            if not isinstance(data, dict):
                raise ValueError("request body must be a JSON object")
            return data

        # -------------------------------------------------------------- routing
        def do_OPTIONS(self) -> None:  # noqa: N802
            self._send(
                204, b"", "text/plain",
                {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "Content-Type",
                 "Access-Control-Allow-Methods": "GET, POST, OPTIONS"},
            )

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html", "/playground"):
                self._send(200, PLAYGROUND_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path in ("/health", "/healthz"):
                self._json(200, state.info())
            elif path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
            elif path == "/v1/models":
                self._json(200, {
                    "object": "list",
                    "data": [{
                        "id": state.model_id, "object": "model", "created": state.started,
                        "owned_by": "loopmoe",
                    }],
                })
            elif path == "/v1/models/" + state.model_id:
                self._json(200, {
                    "id": state.model_id, "object": "model", "created": state.started, "owned_by": "loopmoe"
                })
            else:
                self._error(404, f"unknown path {path}", "not_found_error")

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
            except ValueError as e:
                self._error(400, str(e))
                return
            try:
                if path in ("/v1/chat/completions", "/chat/completions"):
                    _, resp = state.chat(body)
                    if resp.pop("_sse", False):
                        self._stream_chat(resp)
                        return
                    self._json(200, resp)
                elif path in ("/v1/completions", "/completions"):
                    _, resp = state.complete(body)
                    self._json(200, resp)
                else:
                    self._error(404, f"unknown path {path}", "not_found_error")
            except ValueError as e:
                self._error(400, str(e))
            except Exception as e:  # noqa: BLE001
                if state.verbose:
                    traceback.print_exc()
                self._error(500, f"{type(e).__name__}: {e}", "server_error")

        def _stream_chat(self, resp: Dict[str, Any]) -> None:
            content = resp.pop("_stream_payload", "")
            base = {
                "id": resp["id"], "object": "chat.completion.chunk", "created": resp["created"],
                "model": resp["model"],
            }
            chunks = [
                dict(base, choices=[{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}]),
                dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": resp["choices"][0]["finish_reason"]}],
                     usage=resp["usage"], x_loopmoe=resp["x_loopmoe"]),
            ]
            payload = "".join("data: " + json.dumps(c, ensure_ascii=False) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
            body = payload.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    return Handler


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "sft" / "latest.pt"))
    ap.add_argument("--tokenizer", default=str(ROOT / "data" / "tokenizer.json"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--use-raw", action="store_true", help="use raw weights (default EMA shadow)")
    ap.add_argument("--n-loops", type=int, default=None, help="override loop count")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--no-tools", action="store_true", help="default agent config: tools off")
    ap.add_argument("--no-guided", action="store_true", help="default agent config: FSM decoding off")
    ap.add_argument("--trace-log", default=None, help="optional JSONL file to append agent traces")
    ap.add_argument("--verbose", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    state = ServerState(args)
    info = state.info()
    print(
        f"[serve] model={info['model_id']} checkpoint={info['checkpoint']} "
        f"params={info['params_total']:,} total / {info['params_active']:,} active "
        f"loops={info['n_loops']}x{info['n_layers_per_loop']} experts={info['n_experts']}+{info['n_shared']} "
        f"device={info['device']} ema={info['use_ema']}",
        flush=True,
    )
    ThreadingHTTPServer.allow_reuse_address = True
    httpd = ThreadingHTTPServer((args.host, args.port), _make_handler(state))
    print(f"[serve] playground: http://{args.host}:{args.port}/   API: http://{args.host}:{args.port}/v1", flush=True)
    try:
        httpd.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\n[serve] shutting down", flush=True)
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
