#!/usr/bin/env python3
"""Minimal OpenAI-compatible server (no vLLM): ONE base model + optional LoRA adapter, requests handled one at a time.
Models offered:  --base_name (adapter switched off)   and   --adapter_name (base + LoRA adapter).
  python serve_hf.py --model_path ~/papillon/models/Llama-3.1-8B-Instruct --base_name llama31-8b-base \
                     --adapter_path ~/papillon/runs/sft_v1/adapter --adapter_name papillon-sft-v1 --port 8000
"""
import argparse
import contextlib
import threading
import time
import uuid

import torch
import uvicorn
from fastapi import Body, FastAPI
from fastapi.responses import JSONResponse
from transformers import AutoModelForCausalLM, AutoTokenizer

# cluster: cuDNN attention fails with CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH -> use flash / mem-efficient SDPA instead
if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)

ap = argparse.ArgumentParser()
ap.add_argument("--model_path", required=True)
ap.add_argument("--base_name", required=True)
ap.add_argument("--adapter_path", default=None)
ap.add_argument("--adapter_name", default="papillon-sft-v1")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--dtype", default="bfloat16")
ap.add_argument("--device", default="cuda")
ap.add_argument("--max_new_cap", type=int, default=4096)
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.model_path)
model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=getattr(torch, args.dtype),
                                             attn_implementation="sdpa").to(args.device)
gen_cfg = model.generation_config
eos = gen_cfg.eos_token_id if gen_cfg.eos_token_id is not None else tok.eos_token_id
eos_list = eos if isinstance(eos, (list, tuple)) else [eos]
pad = tok.pad_token_id if tok.pad_token_id is not None else eos_list[0]
names = [args.base_name]
if args.adapter_path:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter_path, adapter_name=args.adapter_name)
    names.append(args.adapter_name)
model.eval()
lock = threading.Lock()
app = FastAPI()


def _text(c):
    return c if isinstance(c, str) else "".join(p.get("text", "") for p in c if isinstance(p, dict))


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": n, "object": "model", "created": 0, "owned_by": "local"} for n in names]}


@app.post("/v1/chat/completions")
def chat(body: dict = Body(...)):
    name = body.get("model")
    if name not in names:
        return JSONResponse(status_code=404, content={"error": {"message": f"model {name!r} not served; have {names}",
                                                                 "type": "invalid_request_error", "code": 404}})
    msgs = [{"role": m["role"], "content": _text(m["content"])} for m in body["messages"]]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    enc = tok(text, add_special_tokens=False, return_tensors="pt").to(args.device)   # template already holds BOS
    max_new = min(int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024), args.max_new_cap)
    temp = body.get("temperature")
    temp = 0.0 if temp is None else float(temp)
    kw = dict(max_new_tokens=max_new, eos_token_id=eos, pad_token_id=pad)
    if temp > 0:
        kw.update(do_sample=True, temperature=temp, top_p=float(body.get("top_p") or 1.0))
    else:
        kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    use_base = bool(args.adapter_path) and name == args.base_name
    with lock, torch.inference_mode():
        with (model.disable_adapter() if use_base else contextlib.nullcontext()):
            out = model.generate(**enc, **kw)
    new = out[0, enc["input_ids"].shape[1]:]
    finish = "stop" if (new.numel() and int(new[-1]) in eos_list) else "length"
    content = tok.decode(new, skip_special_tokens=True)
    stops = body.get("stop")
    for s in ([stops] if isinstance(stops, str) else (stops or [])):
        if s and s in content:
            content, finish = content.split(s)[0], "stop"
    n_in, n_out = int(enc["input_ids"].shape[1]), int(new.numel())
    return {"id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "object": "chat.completion", "created": int(time.time()), "model": name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out}}


if __name__ == "__main__":
    print(f"READY: serving {names} on port {args.port}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="info")
