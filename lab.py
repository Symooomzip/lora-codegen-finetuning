"""Local comparison server. Run python lab.py, then visit the printed URL."""
import ast
from contextlib import nullcontext
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
import json
import os
from pathlib import Path
import time
import traceback

ROOT = Path(__file__).resolve().parent
ADAPTER = ROOT / "models" / "lora_adapters"
BASE = os.environ.get("CODEGEN_BASE", "Salesforce/codegen-350M-mono")
MODEL_LOCK = Lock()


def syntax(code):
    if not code.strip():
        return "Empty output"
    try:
        ast.parse(code)
    except SyntaxError as error:
        return f"Syntax error on line {error.lineno}"
    return "Parses as Python"


@lru_cache(maxsize=1)
def load():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER))
    base = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=torch.float16 if device == "cuda" else torch.float32
    )
    model = PeftModel.from_pretrained(base, str(ADAPTER)).to(device).eval()
    return tokenizer, model, device


def compare(prompt, temperature=0.4, limit=100, top_p=0.9, top_k=50):
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 800:
        raise ValueError("Enter a prompt of 1–800 characters.")
    if not (0.1 <= temperature <= 1 and 16 <= limit <= 400
            and 0.5 <= top_p <= 1 and 1 <= top_k <= 100):
        raise ValueError("Settings outside the allowed range.")
    tokenizer, model, device = load()
    import torch

    instruction = f"### Instruction:\n{prompt.strip()}\n\n### Response:\n"
    ids = tokenizer(instruction, return_tensors="pt").input_ids.to(device)
    if ids.shape[1] > 256:
        raise ValueError("Shorten your instruction to fit 256 input tokens.")
    pair = []
    for tuned in (False, True):
        with torch.inference_mode(), (nullcontext() if tuned else model.disable_adapter()):
            torch.manual_seed(42)
            start = time.perf_counter()
            output = model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids),
                max_new_tokens=limit, do_sample=True, temperature=temperature,
                top_p=top_p, top_k=top_k, repetition_penalty=1.2,
                no_repeat_ngram_size=3, pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )[0, ids.shape[1]:].tolist()
            seconds = round(time.perf_counter() - start, 2)
            code = tokenizer.decode(output, skip_special_tokens=True)
            pair.append(dict(code=code, seconds=seconds, tokens=len(output), syntax=syntax(code)))
    return dict(prompt=prompt, pair=pair, device=device, temperature=temperature,
                limit=limit, top_p=top_p, top_k=top_k)


class Lab(BaseHTTPRequestHandler):
    def reply(self, status, data, mime="application/json"):
        body = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?", 1)[0] in {"/", "/index.html", "/os", "/os.html"}:
            html = (ROOT / "index.html").read_bytes()
            self.reply(200, html.replace(b'data-local="off"', b'data-local="on"'), "text/html")
        else:
            self.send_error(404)

    def do_POST(self):
        if (self.path != "/compare" or self.headers.get("Content-Type") != "application/json"
                or self.headers.get("Host") != "127.0.0.1:8765"
                or self.headers.get("Origin") != "http://127.0.0.1:8765"):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 12000:
                return self.send_error(413)
            params = json.loads(self.rfile.read(size))
            # Only one request can switch the shared adapter at a time.
            with MODEL_LOCK:
                result = compare(**params)
        except (ValueError, TypeError) as exc:
            return self.reply(400, dict(error=str(exc)))
        except Exception:
            traceback.print_exc()
            return self.reply(500, dict(error="Model unavailable. Check the terminal and dependencies."))
        self.reply(200, result)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 8765), Lab) as server:
        print("Open http://127.0.0.1:8765", flush=True)
        server.serve_forever()
