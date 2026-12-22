"""Integration tests for the local OpenAI-compatible server (CPU, tiny model)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from http.server import ThreadingHTTPServer

import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for p in (str(ROOT / "src"), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from loopmoe.config import ModelConfig  # noqa: E402
from loopmoe.model import LoopMoE  # noqa: E402

TOK_PATH = ROOT / "data" / "tokenizer.json"
if not TOK_PATH.exists():  # pragma: no cover
    pytest.skip("trained tokenizer not available", allow_module_level=True)

import serve  # noqa: E402


@pytest.fixture(scope="module")
def tiny_ckpt(tmp_path_factory):
    cfg = ModelConfig(
        vocab_size=8192, d_model=32, n_heads=4, n_layers_per_loop=1, n_loops=2,
        d_ff=32, n_experts=4, top_k=2, n_shared=1, max_seq_len=256,
        grad_checkpoint=False,
    )
    torch.manual_seed(3)
    model = LoopMoE(cfg)
    state = {
        "version": 1, "kind": "test", "step": 7,
        "model_config": cfg.to_dict(), "model": model.state_dict(), "ema": None,
    }
    out = tmp_path_factory.mktemp("ckpt") / "latest.pt"
    torch.save(state, out)
    return out


@pytest.fixture(scope="module")
def server(tiny_ckpt, tmp_path_factory):
    trace = tmp_path_factory.mktemp("serve") / "traces.jsonl"
    args = SimpleNamespace(
        checkpoint=str(tiny_ckpt), tokenizer=str(TOK_PATH), host="127.0.0.1", port=0,
        device="cpu", use_raw=False, n_loops=None, model_id="loopmoe-test",
        no_tools=False, no_guided=False, trace_log=str(trace), verbose=False,
    )
    state = serve.ServerState(args)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve._make_handler(state))
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    th.start()
    yield {"url": f"http://127.0.0.1:{port}", "trace": trace, "state": state}
    httpd.shutdown()
    httpd.server_close()


def _get(url):
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read()


def _post(url, payload, raw: bytes | None = None):
    data = raw if raw is not None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read()


# ------------------------------------------------------------------ helpers
def test_request_helpers():
    from loopmoe.agent import AgentConfig

    base = AgentConfig()
    cfg = serve._apply_agent_overrides(
        base, {"tools": False, "guided": False, "self_consistency": 3, "best_of_n": "2",
               "max_new_tokens": "12", "temperature": 0.7, "bogus": 5, "top_p": None}
    )
    assert cfg.use_tools is False and cfg.guided is False
    assert cfg.self_consistency == 3 and cfg.best_of_n == 2
    assert cfg.max_new_tokens == 12 and cfg.temperature == 0.7
    assert cfg.top_p == base.top_p
    # bad values are ignored / clamped
    cfg2 = serve._apply_agent_overrides(base, {"max_new_tokens": -5, "self_consistency": -1, "top_k": "abc"})
    assert cfg2.max_new_tokens == 1 and cfg2.self_consistency == 0 and cfg2.top_k == base.top_k

    assert serve._extract_instruction([{"role": "system", "content": "x"},
                                       {"role": "user", "content": "hello"}]) == "hello"
    assert serve._extract_instruction([{"role": "user", "content": [
        {"type": "text", "text": "part1"}, {"type": "text", "text": "part2"}]}]) == "part1\npart2"
    with pytest.raises(ValueError):
        serve._extract_instruction({"messages": []})
    with pytest.raises(ValueError):
        serve._extract_instruction(None)
    assert serve._text_answer("garbage", "19", True) == "#### 19"
    assert serve._text_answer("garbage", "positive", True) == "Answer: positive"
    assert serve._text_answer(" real text ", "19", False) == "real text"


# ------------------------------------------------------------------- server
def test_index_health_models(server):
    code, ctype, body = _get(server["url"] + "/")
    assert code == 200 and "text/html" in ctype
    assert b"Loop" in body and b"/v1/chat/completions" in body

    code, _, body = _get(server["url"] + "/health")
    j = json.loads(body)
    assert code == 200 and j["status"] == "ok" and j["model_id"] == "loopmoe-test"
    assert j["n_experts"] == 4 and j["n_loops"] == 2 and j["params_total"] > 0
    assert j["device"] == "cpu" and j["use_ema"] is False

    code, _, body = _get(server["url"] + "/v1/models")
    j = json.loads(body)
    assert code == 200 and j["object"] == "list" and j["data"][0]["id"] == "loopmoe-test"
    code, _, _ = _get(server["url"] + "/v1/models/loopmoe-test")
    assert code == 200
    code, _, _ = _get(server["url"] + "/nope")
    assert code == 404


def test_chat_completion_tool_flow(server):
    body = {
        "model": "loopmoe-test",
        "messages": [{"role": "user", "content": "Compute 12 + 7."}],
        "loopmoe": {"tools": True, "guided": True, "max_new_tokens": 8, "tool_max_new_tokens": 10},
    }
    code, ctype, raw = _post(server["url"] + "/v1/chat/completions", body)
    assert code == 200 and "application/json" in ctype
    j = json.loads(raw)
    assert j["object"] == "chat.completion" and j["choices"][0]["message"]["role"] == "assistant"
    x = j["x_loopmoe"]
    assert x["answer"] == "19" and x["guided"] is True and x["loops"] == 2
    assert len(x["tool_calls"]) == 1 and x["tool_calls"][0]["tool"] == "CALC"
    assert x["tool_calls"][0]["observation"] == "19"
    assert "#### 19" in j["choices"][0]["message"]["content"]
    assert j["usage"]["completion_tokens"] >= 0
    # trace got appended to the JSONL log
    lines = [json.loads(l) for l in server["trace"].read_text(encoding="utf-8").splitlines() if l.strip()]
    assert lines and lines[-1]["trace"]["instruction"] == "Compute 12 + 7."


def test_chat_completion_modes_and_errors(server):
    # no tools, plain greedy
    body = {"messages": [{"role": "user", "content": "Say hello."}],
            "loopmoe": {"tools": False, "guided": False, "max_new_tokens": 6},
            "max_tokens": 5, "temperature": 0.0}
    code, _, raw = _post(server["url"] + "/v1/chat/completions", body)
    assert code == 200
    j = json.loads(raw)
    assert j["x_loopmoe"]["tool_calls"] == [] and j["x_loopmoe"]["guided"] is False

    # self-consistency (k=2) and best-of-N (n=2)
    body["loopmoe"] = {"tools": False, "guided": False, "max_new_tokens": 4, "self_consistency": 2}
    code, _, raw = _post(server["url"] + "/v1/chat/completions", body)
    j = json.loads(raw)
    assert code == 200 and j["x_loopmoe"]["vote"]["k"] == 2
    body["loopmoe"] = {"tools": False, "guided": False, "max_new_tokens": 4, "best_of_n": 2}
    code, _, raw = _post(server["url"] + "/v1/chat/completions", body)
    j = json.loads(raw)
    assert code == 200 and j["x_loopmoe"]["best_of_n"]["n"] == 2

    # streaming
    body = {"messages": [{"role": "user", "content": "Compute 2 + 2."}], "stream": True,
            "loopmoe": {"max_new_tokens": 6}}
    code, ctype, raw = _post(server["url"] + "/v1/chat/completions", body)
    assert code == 200 and "text/event-stream" in ctype
    text = raw.decode("utf-8")
    chunks = [ln[len("data: "):] for ln in text.splitlines() if ln.startswith("data: ")]
    assert chunks[-1] == "[DONE]"
    first = json.loads(chunks[0])
    assert first["object"] == "chat.completion.chunk" and "content" in first["choices"][0]["delta"]

    # errors
    code, _, raw = _post(server["url"] + "/v1/chat/completions", None, raw=b"{not json")
    assert code == 400 and json.loads(raw)["error"]["type"] == "invalid_request_error"
    code, _, raw = _post(server["url"] + "/v1/chat/completions", {"messages": []})
    assert code == 400
    code, _, raw = _post(server["url"] + "/v1/unknown", {})
    assert code == 404


def test_completions_endpoint(server):
    body = {"prompt": "Hello", "max_tokens": 6, "temperature": 0.0}
    code, _, raw = _post(server["url"] + "/v1/completions", body)
    assert code == 200
    j = json.loads(raw)
    assert j["object"] == "text_completion"
    assert isinstance(j["choices"][0]["text"], str)
    assert j["usage"]["prompt_tokens"] > 0
    # echo + temperature sampling
    body = {"prompt": "Hello", "max_tokens": 4, "temperature": 0.8, "top_p": 0.95, "echo": True, "seed": 5}
    code, _, raw = _post(server["url"] + "/v1/completions", body)
    j = json.loads(raw)
    assert code == 200 and j["choices"][0]["text"].startswith("Hello")
    code, _, raw = _post(server["url"] + "/v1/completions", {"prompt": ""})
    assert code == 400
