"""vLLM generation in its own process (GPU memory is fully freed when it exits).
Input jsonl rows: {"id", "messages"}; output jsonl rows: {"id", "sample", "text", "finish"}."""
import argparse, json

from transformers import AutoConfig
from vllm import LLM, SamplingParams

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--prompts", required=True)
p.add_argument("--out", required=True)
p.add_argument("--dtype", default="float16")
p.add_argument("--tp", type=int, default=1)
p.add_argument("--max-model-len", type=int, default=4096)
p.add_argument("--max-tokens", type=int, default=1024)
p.add_argument("--n", type=int, default=1)
p.add_argument("--temperature", type=float, default=0.0)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()

rows = [json.loads(line) for line in open(a.prompts)]
# text-only prompts: switch off image input, otherwise vLLM profiles the vision encoder with
# dummy images, which runs out of memory on a T4 (Gemma 3 is multimodal)
mm = {"limit_mm_per_prompt": {"image": 0}} if hasattr(AutoConfig.from_pretrained(a.model), "vision_config") else {}
llm = LLM(a.model, dtype=a.dtype, tensor_parallel_size=a.tp, max_model_len=a.max_model_len,
          seed=a.seed, gpu_memory_utilization=0.9, **mm)
params = SamplingParams(n=a.n, temperature=a.temperature, max_tokens=a.max_tokens, seed=a.seed)
outs = llm.chat([r["messages"] for r in rows], params)
with open(a.out, "w") as f:
    for r, o in zip(rows, outs):
        for k, c in enumerate(o.outputs):
            f.write(json.dumps({"id": r["id"], "sample": k, "text": c.text, "finish": c.finish_reason},
                               ensure_ascii=False) + "\n")
