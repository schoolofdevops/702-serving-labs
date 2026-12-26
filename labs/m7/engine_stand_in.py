#!/usr/bin/env python3
"""A stand-in for two engines, for a laptop with no GPU.

One small server plays two engines at once. Everything under /vllm answers the way the course's
fact sheet says vLLM v0.35.0 answers, and everything under /sglang the way SGLang v1.0.1 answers:

  thinking text in `reasoning` (vLLM) or `reasoning_content` (SGLang), the answer in `content`
  a tool call as a list of calls whose `arguments` is one JSON string
  a finish reason of stop, length or tool_calls
  an adapter named as `ticket-adapter` (vLLM) or `small:ticket-adapter` (SGLang)

THESE REPLIES ARE SCRIPTED. They are not a recording of either engine, and nothing here says one
engine is right and the other wrong. Real engines cannot be made to send one wrong tool argument on
demand, so the SGLang side sends one on purpose (order 1042 becomes 1024). Start the server with
--no-planted-fault to switch that off.

A "token" is one word, as in the module 2 mock server. Replies are never streamed.
Python standard library only. Binds to 127.0.0.1 unless told otherwise.
"""
import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

THINK = ("The user sends a short message. I should work out what they need first. "
         "Then I will write one short, polite answer.").split()
HELLO = "Hello! How can I help you today?".split()
STEPS = "Your order is packed. Your order is on its way. You will get a receipt by email.".split()
ADAPTER_ANSWER = "[ticket adapter] Category: delivery. Priority: normal.".split()
TOOL_COST = 8                 # a tool call costs eight tokens, whatever the arguments are
OUTPUT_CAP = 256              # the most one reply may hold
ENGINES = ("vllm", "sglang")
LOOPBACK = {"127.0.0.1", "::1", "localhost"}
THINKING_FIELD = {"vllm": "reasoning", "sglang": "reasoning_content"}
MODELS = {"vllm": ("small", "ticket-adapter"), "sglang": ("small", "small:ticket-adapter")}


def error(status, message, kind="invalid_request_error", param=None):
    return status, {"error": {"message": message, "type": kind, "param": param, "code": status}}


def swap_last_two_digits(n):
    s = str(n)
    return int(s[:-2] + s[-1] + s[-2]) if len(s) >= 2 else n


def _json_from_schema(schema):
    """Build a value that fits a small schema. The stand-in has no grammar backend."""
    if "enum" in schema:
        return schema["enum"][0]
    kind = schema.get("type")
    if kind == "object":
        return {k: _json_from_schema(v) for k, v in (schema.get("properties") or {}).items()}
    if kind == "array":
        return [_json_from_schema(schema.get("items") or {})]
    return {"string": "delivery", "boolean": True, "integer": 1, "number": 1.0}.get(kind, None)


def _last_user_text(messages):
    for m in reversed(messages):
        if m.get("role") == "user":
            return str(m.get("content") or "")
    return ""


def build_reply(engine, req, planted_fault=True):
    """Return (http_status, body) for one chat request to one engine."""
    try:
        messages = req["messages"]
        if not isinstance(messages, list) or not messages:
            raise TypeError("messages")
    except (KeyError, TypeError, AttributeError):
        return error(400, "request body needs a non-empty messages list", param="messages")
    if req.get("stream"):
        return error(400, "the stand-in does not stream: send stream false", param="stream")
    model = req.get("model") or "small"
    if model not in MODELS[engine]:
        return error(404, f"The model `{model}` does not exist.", "NotFoundError", "model")
    want = req.get("max_tokens", req.get("max_completion_tokens", OUTPUT_CAP))
    if not isinstance(want, int) or isinstance(want, bool) or want < 1:
        return error(400, "max_tokens must be a positive integer", param="max_tokens")
    limit = min(want, OUTPUT_CAP)

    kwargs = req.get("chat_template_kwargs") or {}
    thinking = kwargs.get("enable_thinking", True) is not False
    tools = req.get("tools") or []
    user_text = _last_user_text(messages)
    last_role = messages[-1].get("role")
    rf = req.get("response_format") or {}

    # What the model would write after its thinking: an answer, or a tool call.
    tool_call = None
    answer = None
    if model.endswith("ticket-adapter"):
        answer = " ".join(ADAPTER_ANSWER)
    elif tools and req.get("tool_choice") != "none" and last_role == "user":
        number = re.search(r"\b(\d{3,})\b", user_text)
        if number:
            fn = tools[0].get("function", {})
            props = (fn.get("parameters") or {}).get("properties") or {}
            arg = next(iter(props), "order_id")
            value = int(number.group(1))
            if engine == "sglang" and planted_fault:
                value = swap_last_two_digits(value)
            tool_call = (fn.get("name", "tool"), {arg: value})
    if tool_call is None and answer is None:
        if last_role == "tool":
            seen = re.search(r"\d+", str(messages[-1].get("content") or ""))
            answer = f"Order {seen.group(0)} is on its way." if seen else "Your order is on its way."
        elif rf.get("type") == "json_schema":
            schema = (rf.get("json_schema") or {}).get("schema") or {}
            answer = json.dumps(_json_from_schema(schema))
        elif "steps" in user_text.lower():
            answer = " ".join(STEPS)
        else:
            answer = " ".join(HELLO)

    # One list of tokens, in the order the model writes them.
    plan = [("think", w) for w in THINK] if thinking else []
    finish = "stop"
    if tool_call is not None:
        plan += [("tool", "<tool_call>")] * TOOL_COST
        finish = "tool_calls"
    else:
        plan += [("answer", w) for w in answer.split()]
        stop = req.get("stop")
        stops = [stop] if isinstance(stop, str) else [s for s in (stop or []) if isinstance(s, str) and s]
        text = " ".join(w for f, w in plan if f == "answer")
        cut = min((text.find(s) for s in stops if s in text), default=-1)
        if cut >= 0:
            kept = text[:cut].split()
            plan = [p for p in plan if p[0] != "answer"] + [("answer", w) for w in kept]
    if len(plan) > limit:
        plan, finish = plan[:limit], "length"

    think = " ".join(w for f, w in plan if f == "think")
    text = " ".join(w for f, w in plan if f == "answer")
    msg = {"role": "assistant", "content": text if text else None}
    if think:
        msg[THINKING_FIELD[engine]] = think
    if tool_call is not None and sum(1 for f, _ in plan if f == "tool") == TOOL_COST:
        name, args = tool_call
        msg["tool_calls"] = [{"id": "call-1", "type": "function",
                              "function": {"name": name, "arguments": json.dumps(args)}}]
    body = {"id": f"stand-in-{engine}", "object": "chat.completion", "model": model,
            "choices": [{"index": 0, "finish_reason": finish, "message": msg}],
            "usage": {"prompt_tokens": len(user_text.split()), "completion_tokens": len(plan),
                      "total_tokens": len(user_text.split()) + len(plan)}}
    return 200, body


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class StandIn:
    def __init__(self, host="127.0.0.1", port=8000, planted_fault=True):
        self.host = host
        self.planted_fault = planted_fault
        self._httpd = _Server((host, port), self._handler())
        self.port = self._httpd.server_address[1]
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self):
        self._httpd.shutdown()
        self._httpd.server_close()

    def serve_forever(self):
        self._httpd.serve_forever()

    def _handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, obj=None):
                data = b"" if obj is None else json.dumps(obj).encode()
                self.send_response(status)
                if obj is not None:
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _split(self):
                parts = self.path.split("/", 2)       # ["", "vllm", "v1/chat/completions"]
                if len(parts) == 3 and parts[1] in ENGINES:
                    return parts[1], "/" + parts[2]
                return None, self.path

            def do_GET(self):
                engine, path = self._split()
                if self.path == "/health":
                    return self._send(200)
                if engine and path == "/v1/models":
                    return self._send(200, {"object": "list", "data": [
                        {"id": m, "object": "model"} for m in MODELS[engine]]})
                if engine and path == "/health":
                    return self._send(200)
                self._send(*error(404, "not found", "NotFoundError"))

            def do_POST(self):
                engine, path = self._split()
                if not engine or path != "/v1/chat/completions":
                    return self._send(*error(404, "not found", "NotFoundError"))
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(n) or b"{}")
                    if not isinstance(req, dict):
                        raise ValueError("not an object")
                except ValueError:
                    return self._send(*error(400, "request body is not valid chat JSON"))
                self._send(*build_reply(engine, req, outer.planted_fault))

        return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-planted-fault", action="store_true",
                    help="stop the SGLang side from sending one wrong tool argument")
    a = ap.parse_args()
    if a.host not in LOOPBACK:
        ap.error("refusing to bind to a non-loopback address")
    s = StandIn(a.host, a.port, planted_fault=not a.no_planted_fault)
    fault = "off" if a.no_planted_fault else "on: the sglang side sends one wrong tool argument"
    print(f"stand-in on http://{a.host}:{s.port}/vllm and /sglang", flush=True)
    print(f"scripted replies, not real engines; planted fault {fault}", flush=True)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
