# -*- coding: utf-8 -*-
"""Fingerprint one machine: do you get the same bits as everyone else?

This script measures ONE machine. It does not compare anything on its own.
It writes a fingerprint:
  - the bf16 bit patterns of the residual stream, layer by layer, for each prompt;
  - the tokens produced by greedy decoding.

Run it on two machines, then put the two fingerprints side by side with compare.py.

Two execution modes:
  default     the ordinary bf16 stack, the way an inference engine runs today
  consistent  a float64 reference path with correct rounding to the bf16 grid

Usage:
    python same_bits.py --label my-cpu
    python same_bits.py --label my-gpu --device cuda
    python same_bits.py --label quick --prompts 2 --tokens 8
"""
import os
import sys

# The thread count must be set BEFORE torch is imported, or OpenMP ignores it.
def _arg(name, default=None):
    if name in sys.argv:
        return sys.argv[sys.argv.index(name) + 1]
    return default


_threads = _arg("--threads")
if _threads and int(_threads) > 0:
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_var] = str(int(_threads))

import argparse            # noqa: E402
import gc                  # noqa: E402
import hashlib             # noqa: E402
import json                # noqa: E402
import math                # noqa: E402
import time                # noqa: E402

import numpy as np         # noqa: E402
import torch               # noqa: E402
import torch.nn.functional as F   # noqa: E402

MODES = ["default", "consistent"]
MODEL_REPO = "Qwen/Qwen3-0.6B"


def round_to_bf16(x):
    """Correctly round a float64 tensor to the bf16 grid (nearest, ties to even).

    The result stays in float64 but holds only values that are exactly
    representable in bf16, so later arithmetic starts from an exact value.
    """
    _, e = torch.frexp(x)
    q = torch.clamp(e.to(torch.int64) - 8, min=-133)
    return torch.ldexp(torch.round(torch.ldexp(x, -q)), q)


def bit_pattern(x):
    """The bf16 bit pattern of a tensor, as int16, on the CPU."""
    return x.detach().to("cpu").to(torch.bfloat16).contiguous().view(torch.int16)


class Qwen3:
    """A small, readable Qwen3 forward pass, written twice over.

    `forward_default` follows what an inference engine does today: bf16
    throughout, native kernels, whatever summation order the hardware picks.

    `forward_consistent` computes in float64 and rounds correctly to the bf16
    grid at every step, so neither the rounding of the activation functions nor
    the order of the additions depends on the machine.
    """

    def __init__(self, cfg, state_dict, device):
        self.cfg, self.dev = cfg, device
        self.H = cfg["num_attention_heads"]
        self.Hkv = cfg["num_key_value_heads"]
        self.hd = cfg.get("head_dim") or cfg["hidden_size"] // self.H
        self.eps = cfg["rms_norm_eps"]
        self.theta = cfg.get("rope_theta", 1e6)
        self.L = cfg["num_hidden_layers"]
        self.w16 = {k: v.to(device=device, dtype=torch.bfloat16)
                    for k, v in state_dict.items()}
        if "lm_head.weight" not in self.w16:
            self.w16["lm_head.weight"] = self.w16["model.embed_tokens.weight"]
        self.w64 = {}

    def free64(self):
        """Drop the float64 copies of the weights (about 4x the model size)."""
        self.w64.clear()

    def W64(self, name):
        if name not in self.w64:
            self.w64[name] = self.w16[name].double()
        return self.w64[name]

    @staticmethod
    def rotate_half(x):
        a, b = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return torch.cat([-b, a], -1)

    # ------------------------------------------------------------------ consistent path
    def _linear(self, x, name):
        return round_to_bf16(x.double() @ self.W64(name).T)

    def _rmsnorm(self, x, wname):
        var = (x.double() ** 2).mean(-1, keepdim=True)
        r = 1.0 / torch.sqrt(var + self.eps)
        return round_to_bf16(self.W64(wname) * round_to_bf16(x.double() * r))

    def _rope(self, T):
        steps = torch.arange(0, self.hd, 2, dtype=torch.float64, device=self.dev)
        inv = 1.0 / (self.theta ** (steps / self.hd))
        fr = torch.arange(T, dtype=torch.float64, device=self.dev)[:, None] * inv[None]
        emb = torch.cat([fr, fr], -1)
        return round_to_bf16(torch.cos(emb)), round_to_bf16(torch.sin(emb))

    def forward_consistent(self, ids, keep_states=False):
        T = ids.shape[0]
        x = self.W64("model.embed_tokens.weight")[ids]
        cos, sin = self._rope(T)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=self.dev), 1)
        states = [x] if keep_states else None
        rep = self.H // self.Hkv
        scale = 1.0 / math.sqrt(self.hd)
        for i in range(self.L):
            p = f"model.layers.{i}."
            h = self._rmsnorm(x, p + "input_layernorm.weight")
            q = self._linear(h, p + "self_attn.q_proj.weight").view(T, self.H, self.hd)
            k = self._linear(h, p + "self_attn.k_proj.weight").view(T, self.Hkv, self.hd)
            v = self._linear(h, p + "self_attn.v_proj.weight").view(T, self.Hkv, self.hd)
            q = self._rmsnorm(q, p + "self_attn.q_norm.weight").transpose(0, 1)
            k = self._rmsnorm(k, p + "self_attn.k_norm.weight").transpose(0, 1)
            v = v.transpose(0, 1)
            q = round_to_bf16(q * cos + self.rotate_half(q) * sin)
            k = round_to_bf16(k * cos + self.rotate_half(k) * sin)
            k = k.repeat_interleave(rep, 0)
            v = v.repeat_interleave(rep, 0)

            s = (q @ k.transpose(-1, -2)) * scale
            s = s.masked_fill(mask, float("-inf"))
            e = torch.exp(s - s.amax(-1, keepdim=True))
            pr = round_to_bf16(e / e.sum(-1, keepdim=True))
            o = round_to_bf16(pr @ v)

            o = o.transpose(0, 1).reshape(T, self.H * self.hd)
            x = round_to_bf16(x + self._linear(o, p + "self_attn.o_proj.weight"))

            h = self._rmsnorm(x, p + "post_attention_layernorm.weight")
            g = self._linear(h, p + "mlp.gate_proj.weight")
            u = self._linear(h, p + "mlp.up_proj.weight")
            silu = round_to_bf16(g / (1.0 + torch.exp(-g)))
            x = round_to_bf16(x + self._linear(round_to_bf16(silu * u),
                                               p + "mlp.down_proj.weight"))
            if keep_states:
                states.append(x)
        h = self._rmsnorm(x, "model.norm.weight")
        return self._linear(h, "lm_head.weight"), states

    # ------------------------------------------------------------------ default path
    def forward_default(self, ids, keep_states=False):
        """The ordinary stack: bf16 throughout, native kernels."""
        w = self.w16
        T = ids.shape[0]

        def norm(x, wn):
            xf = x.float()
            var = xf.pow(2).mean(-1, keepdim=True)
            return w[wn] * (xf * torch.rsqrt(var + self.eps)).to(torch.bfloat16)

        steps = torch.arange(0, self.hd, 2, dtype=torch.int64, device=self.dev).float()
        inv = 1.0 / (self.theta ** (steps / self.hd))
        fr = torch.arange(T, dtype=torch.float32, device=self.dev)[:, None] * inv[None]
        emb = torch.cat([fr, fr], -1)
        cos = emb.cos().to(torch.bfloat16)
        sin = emb.sin().to(torch.bfloat16)
        x = w["model.embed_tokens.weight"][ids]
        states = [x] if keep_states else None
        rep = self.H // self.Hkv
        for i in range(self.L):
            p = f"model.layers.{i}."
            h = norm(x, p + "input_layernorm.weight")
            q = F.linear(h, w[p + "self_attn.q_proj.weight"]).view(1, T, self.H, self.hd)
            k = F.linear(h, w[p + "self_attn.k_proj.weight"]).view(1, T, self.Hkv, self.hd)
            v = F.linear(h, w[p + "self_attn.v_proj.weight"]).view(1, T, self.Hkv, self.hd)
            q = norm(q, p + "self_attn.q_norm.weight").transpose(1, 2)
            k = norm(k, p + "self_attn.k_norm.weight").transpose(1, 2)
            v = v.transpose(1, 2)
            q = q * cos + self.rotate_half(q) * sin
            k = k * cos + self.rotate_half(k) * sin
            k = k.repeat_interleave(rep, 1)
            v = v.repeat_interleave(rep, 1)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               scale=1.0 / math.sqrt(self.hd))
            o = o.transpose(1, 2).reshape(T, self.H * self.hd)
            x = x + F.linear(o, w[p + "self_attn.o_proj.weight"])
            h = norm(x, p + "post_attention_layernorm.weight")
            gate = F.silu(F.linear(h, w[p + "mlp.gate_proj.weight"]))
            up = F.linear(h, w[p + "mlp.up_proj.weight"])
            x = x + F.linear(gate * up, w[p + "mlp.down_proj.weight"])
            if keep_states:
                states.append(x)
        return F.linear(norm(x, "model.norm.weight"), w["lm_head.weight"]), states

    def forward(self, ids, mode, keep_states=False):
        if mode == "default":
            return self.forward_default(ids, keep_states)
        if mode == "consistent":
            return self.forward_consistent(ids, keep_states)
        raise ValueError(f"unknown mode: {mode}")

    @torch.no_grad()
    def generate(self, ids, n, mode):
        ids = ids.clone()
        for _ in range(n):
            logits, _ = self.forward(ids, mode)
            # The same tie-breaking rule everywhere, so only arithmetic differs.
            nxt = int(torch.argmax(logits[-1].to("cpu").float()))
            ids = torch.cat([ids, torch.tensor([nxt], device=ids.device)])
        return ids.tolist()


def find_model(path):
    """Return a local directory holding the model, downloading it if needed."""
    if path and os.path.isdir(path) and any(f.endswith(".safetensors")
                                            for f in os.listdir(path)):
        return path
    target = path or "./Qwen3-0.6B"
    print(f"model not found in {target}: downloading {MODEL_REPO} "
          f"(about 1.2 GB)...", flush=True)
    from huggingface_hub import snapshot_download
    return snapshot_download(MODEL_REPO, local_dir=target,
                             allow_patterns=["*.json", "*.safetensors", "*.txt",
                                             "*.model"])


def load(model_dir):
    from safetensors.torch import load_file
    with open(os.path.join(model_dir, "config.json")) as fh:
        cfg = json.load(fh)
    state_dict = {}
    for f in sorted(os.listdir(model_dir)):
        if f.endswith(".safetensors"):
            state_dict.update(load_file(os.path.join(model_dir, f)))
    return cfg, state_dict


PROMPTS = [
    "The capital of France is",
    "Explain in one sentence why the sky is blue:",
    "def fibonacci(n):",
    "Write a short poem about the sea.",
    "La recette de la tarte aux pommes commence par",
    "List three prime numbers greater than 100:",
    "Translate to French: The weather is nice today.",
    "What is 17 multiplied by 23? Answer:",
    "In 1969, the first humans to walk on the Moon were",
    "A good way to learn a new programming language is",
    "Summarize the plot of Romeo and Juliet in two sentences:",
    "The derivative of sin(x) is",
]


def main():
    ap = argparse.ArgumentParser(description="Fingerprint one machine.")
    ap.add_argument("--model", default="./Qwen3-0.6B",
                    help="model directory; downloaded here if absent")
    ap.add_argument("--device", default="cpu", help="cpu, cuda, xpu, ...")
    ap.add_argument("--threads", type=int, default=0,
                    help="CPU threads; 0 lets PyTorch decide")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--label", required=True,
                    help="short name for this run, e.g. my-laptop")
    a = ap.parse_args()

    if a.threads > 0:
        torch.set_num_threads(a.threads)

    torch.manual_seed(0)
    model_dir = find_model(a.model)
    cfg, state_dict = load(model_dir)

    tokenizer = None
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
    except Exception as ex:                                  # noqa: BLE001
        print("tokenizer unavailable:", ex)

    prompts = PROMPTS[: a.prompts]
    encoded = [torch.tensor(tokenizer(p)["input_ids"]) if tokenizer
               else torch.randint(0, cfg["vocab_size"], (12,)) for p in prompts]

    model = Qwen3(cfg, state_dict, a.device)
    del state_dict
    gc.collect()

    info = {
        "label": a.label,
        "device": a.device,
        "threads_requested": a.threads,
        "threads_pytorch": torch.get_num_threads(),
        "torch": torch.__version__,
        "prompts": len(prompts),
        "tokens": a.tokens,
        "model": MODEL_REPO,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if a.device.startswith("cuda") and torch.cuda.is_available():
        info["device_name"] = torch.cuda.get_device_name(0)
        info["cuda"] = torch.version.cuda
    print("context:", json.dumps(info), flush=True)

    out = {"info": info, "modes": {}}
    fingerprints = {}
    for mode in a.modes.split(","):
        t0 = time.time()
        try:
            tokens, texts = [], []
            with torch.no_grad():
                for p, ids in enumerate(encoded):
                    _, states = model.forward(ids.to(a.device), mode,
                                              keep_states=True)
                    for layer, s in enumerate(states):
                        fingerprints[f"{mode}|{p}|{layer}"] = bit_pattern(s).numpy()
                    g = model.generate(ids.to(a.device), a.tokens, mode)
                    tokens.append(g[len(ids):])
                    texts.append(tokenizer.decode(g[len(ids):]) if tokenizer else "")
                    print(f"  [{mode}] prompt {p + 1}/{len(encoded)}", flush=True)
            # One checksum over every layer, to compare two runs at a glance.
            h = hashlib.sha256()
            for p in range(len(encoded)):
                for layer in range(model.L + 1):
                    h.update(fingerprints[f"{mode}|{p}|{layer}"].tobytes())
            out["modes"][mode] = {
                "tokens": tokens,
                "texts": texts,
                "fingerprint": h.hexdigest()[:32],
                "seconds": round(time.time() - t0, 1),
            }
            print(f"[{mode:11s}] done in {time.time() - t0:.0f}s  "
                  f"fingerprint {h.hexdigest()[:16]}", flush=True)
        except Exception as ex:                              # noqa: BLE001
            out["modes"][mode] = {"error": f"{type(ex).__name__}: {ex}"}
            print(f"[{mode:11s}] FAILED: {type(ex).__name__}: {ex}", flush=True)
        model.free64()        # frees several GB between modes
        gc.collect()
        with open(f"result_{a.label}.json", "w") as fh:
            json.dump(out, fh, indent=1, ensure_ascii=False)

    np.savez_compressed(f"layers_{a.label}.npz", **fingerprints)
    print(f"\ndone. wrote result_{a.label}.json and layers_{a.label}.npz")


if __name__ == "__main__":
    main()
