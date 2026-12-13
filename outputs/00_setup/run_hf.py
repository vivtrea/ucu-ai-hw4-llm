"""Batched generation with Hugging Face models: same CLI and jsonl format as run_vllm.py.
Gemma 3 on a T4: no bfloat16, and float16 overflows. Default ('4bit'): Unsloth with 4-bit weights; Unsloth handles
the overflow by computing in float32, and the 4-bit model fits one T4, so each GPU runs a copy on part of the rows
(the same setup as QLoRA fine-tuning in 05). Fallback ('float32'): plain transformers, one copy over all GPUs."""
import argparse, json, os, subprocess, sys, time

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--prompts", required=True)
p.add_argument("--out", required=True)
p.add_argument("--dtype", default="4bit", choices=["4bit", "float32"])
p.add_argument("--max-tokens", type=int, default=1024)
p.add_argument("--n", type=int, default=1)
p.add_argument("--temperature", type=float, default=0.0)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--batch-size", type=int, default=16, help="sequences per generate call")
p.add_argument("--max-model-len", type=int, default=2048)
p.add_argument("--shard", default=None, help="internal: i/k")
a = p.parse_args()

import torch

if a.shard is None and a.dtype == "4bit":  # one worker process per GPU
    # worker logs (long library banners) go to files; only progress lines are printed
    k = max(torch.cuda.device_count(), 1)
    logs = [f"{a.out}.{i}.log" for i in range(k)]
    procs = [subprocess.Popen([sys.executable, __file__, *sys.argv[1:], "--shard", f"{i}/{k}"],
                              stdout=open(logs[i], "w"), stderr=subprocess.STDOUT,
                              env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i),
                                   "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}) for i in range(k)]
    shown = [None] * k
    while True:
        done = all(pr.poll() is not None for pr in procs)
        for i in range(k):
            prog = [l for l in open(logs[i], errors="ignore").read().splitlines() if l.startswith("worker ")]
            if prog and prog[-1] != shown[i]:
                shown[i] = prog[-1]
                print(shown[i], flush=True)
        if done:
            break
        time.sleep(20)
    for i, pr in enumerate(procs):
        if pr.returncode:
            print("\n".join(open(logs[i], errors="ignore").read().splitlines()[-40:]))
            sys.exit(f"generation worker {i} failed (log above: last 40 lines of {logs[i]})")
    with open(a.out, "w") as f:
        for i in range(k):
            f.write(open(f"{a.out}.{i}").read())
            os.remove(f"{a.out}.{i}")
            os.remove(logs[i])
    sys.exit(0)

i, k = map(int, (a.shard or "0/1").split("/"))
rows = [json.loads(line) for line in open(a.prompts)][i::k]
if a.dtype == "4bit":
    from unsloth import FastModel
    model, tok = FastModel.from_pretrained(a.model, max_seq_length=a.max_model_len, load_in_4bit=True)
    FastModel.for_inference(model)
else:
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=torch.float32, device_map="auto" if torch.cuda.is_available() else None).eval()
    tok = AutoTokenizer.from_pretrained(a.model)
tok = getattr(tok, "tokenizer", tok)  # Unsloth returns a processor for multimodal models
tok.padding_side = "left"
eos = model.generation_config.eos_token_id
eos = set(eos if isinstance(eos, list) else [eos])
torch.manual_seed(a.seed)

texts = [tok.apply_chat_template(r["messages"], add_generation_prompt=True, tokenize=False) for r in rows]
order = sorted(range(len(rows)), key=lambda j: len(texts[j]))  # similar lengths in a batch: less padding
items = [(j, s) for j in order for s in range(a.n)]  # n samples = the prompt repeated n times in the batch


def generate(chunk):
    """Token ids generated for each (row, sample); a batch that runs out of GPU memory is split in half."""
    enc = tok([texts[j] for j, _ in chunk], return_tensors="pt", padding=True,
              add_special_tokens=False).to(model.device)
    try:
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=a.max_tokens, do_sample=a.temperature > 0,
                                 temperature=a.temperature or None, pad_token_id=tok.pad_token_id)
        return gen[:, enc["input_ids"].shape[1]:].tolist()
    except torch.cuda.OutOfMemoryError:
        if len(chunk) == 1:
            raise
    del enc
    torch.cuda.empty_cache()
    print(f"worker {i}/{k}: out of memory with {len(chunk)} sequences, splitting the batch", flush=True)
    return generate(chunk[:len(chunk) // 2]) + generate(chunk[len(chunk) // 2:])

with open(f"{a.out}.{i}" if a.shard else a.out, "w") as f:
    for b in range(0, len(items), a.batch_size):
        chunk = items[b:b + a.batch_size]
        for (j, s), ids in zip(chunk, generate(chunk)):
            stop = any(t in eos for t in ids)
            f.write(json.dumps({"id": rows[j]["id"], "sample": s, "text": tok.decode(ids, skip_special_tokens=True),
                                "finish": "stop" if stop else "length"}, ensure_ascii=False) + "\n")
        if (b // a.batch_size) % 10 == 0:
            print(f"worker {i}/{k}: {b + len(chunk)}/{len(items)} sequences", flush=True)
print(f"worker {i}/{k}: done, {len(items)} sequences", flush=True)
