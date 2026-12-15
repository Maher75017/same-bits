# Recorded runs

Two machines, the same model, the same prompts, the same greedy decoding.

| | machine A | machine B |
|---|---|---|
| device | Intel Core Ultra 5 235U, 7 threads | NVIDIA GeForce RTX 5090 |
| PyTorch | 2.15.0+cpu | 2.14.1+cu130, CUDA 13.0 |
| date | 2026-12-15 | 2026-12-15 |

Model: `Qwen/Qwen3-0.6B` in bf16, 12 prompts, 32 tokens each, greedy decoding,
identical tie-breaking on both sides. Nothing random is left in the loop: every
difference below comes from arithmetic alone.

## Fingerprints

The fingerprint is a SHA-256 over the bf16 bit patterns of the residual stream,
every layer, every prompt. Two machines that agree produce the same one.

| mode | machine A | machine B | |
|---|---|---|---|
| `default` | `2587982d6d75d6e4` | `b6d9298b63e02a1e` | different |
| `consistent` | `d17e6fee17d414ad` | `d17e6fee17d414ad` | **identical** |

## What came out

| mode | generated texts that differ | first layer touched | values differing at the last layer |
|---|---|---|---|
| `default` | 5 of 12 | 1 | 87.16 % |
| `consistent` | 0 of 12 | none | 0 |

In `default` mode the divergence appears in the very first layer and spreads:
by the last layer most of the residual stream differs, and five prompts out of
twelve produce a visibly different answer. In `consistent` mode the two
machines agree on every bf16 value, everywhere.

An earlier run on 2026-12-14, between an RTX 5090 and a different 16-core CPU,
gave 4 differing texts out of 12 and 87.65 % at the last layer — close enough
to suggest the divergence rate is a property of the model and the arithmetic
rather than of the particular pair of machines.

## Files

- `result_laptop-intel.json` — machine A, as written by `same_bits.py`.
- `result_rtx5090.json` — machine B.

Both are the raw output of the script, so you can check the table above without
measuring anything yourself:

```bash
python compare.py results/result_laptop-intel.json results/result_rtx5090.json
```

The per-layer `layers_*.npz` files are a few hundred megabytes each and are not
checked in. Re-create them by running the script yourself; `compare.py` falls
back to comparing texts and fingerprints when they are absent.
