"""Compare SVET-1's forward pass with Hugging Face transformers on small random models."""
import os, json
import numpy as np, torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
from common import run, WORK

torch.manual_seed(0)
cases = {
    "llama_gqa": (LlamaForCausalLM, LlamaConfig(hidden_size=320, intermediate_size=1120, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                  head_dim=80, vocab_size=1000, rms_norm_eps=1e-5, rope_theta=500000.0, tie_word_embeddings=False)),
    "llama_tied": (LlamaForCausalLM, LlamaConfig(hidden_size=320, intermediate_size=640, num_hidden_layers=3, num_attention_heads=5, num_key_value_heads=5,
                   vocab_size=700, rms_norm_eps=1e-5, rope_theta=100000.0, tie_word_embeddings=True)),
    "qwen2_bias": (Qwen2ForCausalLM, Qwen2Config(hidden_size=224, intermediate_size=608, num_hidden_layers=3, num_attention_heads=7, num_key_value_heads=1,
                   vocab_size=800, rms_norm_eps=1e-6, rope_theta=1000000.0, tie_word_embeddings=True, use_sliding_window=False)),
}
ids = [5, 17, 300, 699, 42, 42, 7, 123, 456, 1, 2, 3]
worst_all = 0
for name, (cls, cfg) in cases.items():
    m = cls(cfg)
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.copy_((1 + 0.3 * torch.randn_like(p)) if "norm" in n else (0.3 if n.endswith("bias") else 0.08) * torch.randn_like(p))
    d = os.path.join(WORK, name)
    m.to(torch.bfloat16).save_pretrained(d, safe_serialization=True)
    m = cls.from_pretrained(d).float().eval()  # reload so RoPE tables are recomputed in float32
    with torch.no_grad():
        ref = m(torch.tensor([ids])).logits[0].numpy()
    out = run(["-modeltest", d, "-ids", ",".join(map(str, ids))]).strip().split("\n")
    worst = max(np.abs(np.array(json.loads(l)["logits"]) - ref[p]).max() / np.abs(ref[p]).max() for p, l in enumerate(out))
    worst_all = max(worst_all, worst)
    print(f"{name:11s} positions={len(out)} max relative error {worst:.2e}")
raise SystemExit(1 if worst_all > 1e-4 else 0)
