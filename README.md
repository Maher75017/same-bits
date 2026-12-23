# same-bits

**Does your language model give the same answer on every machine? Measure it.**

Run the same model, the same weights, the same prompts, with greedy decoding
and no randomness anywhere. Then run it on a second machine. The two machines
will not agree.

Here is what that looks like between an Intel laptop CPU and an NVIDIA RTX
5090, on `Qwen3-0.6B` in bf16, 12 prompts, 32 tokens, on 2026-12-15:

| mode | fingerprint, CPU | fingerprint, RTX 5090 | texts that differ |
|---|---|---|---|
| `default` | `2587982d6d75d6e4` | `b6d9298b63e02a1e` | **5 of 12** |
| `consistent` | `d17e6fee17d414ad` | `d17e6fee17d414ad` | **0 of 12** |

The fingerprint is a SHA-256 over the bf16 bit patterns of the residual stream,
every layer, every prompt. In `default` mode the divergence starts at layer 1
and reaches 87 % of the residual stream by the last layer. In `consistent`
mode the two machines agree on every value, everywhere.

Prompt 1 is the clearest. Both machines were asked to continue
*"The capital of France is"*:

```
RTX 5090   Paris. The capital of Italy is Rome. The capital of Spain is Madrid.
CPU        Paris. The capital of France is also the capital of the Republic of France.
```

Same weights. Same prompt. No sampling. Different answer.

## What this repository is

A measurement bench, small enough to read in one sitting. It contains a
hand-written Qwen3 forward pass in two versions:

- **`default`** — bf16 throughout with native kernels, the way an inference
  engine runs today.
- **`consistent`** — the same arithmetic computed in float64 and correctly
  rounded to the bf16 grid at every step, so that neither the rounding of the
  activation functions nor the order of the additions depends on the machine.

It writes a fingerprint per machine. `compare.py` puts two fingerprints side by
side and tells you, layer by layer, where they part company.

## Run it

```bash
pip install torch numpy safetensors huggingface_hub transformers

# on machine A
python same_bits.py --label machine-a

# on machine B
python same_bits.py --label machine-b --device cuda

# then, with both result_*.json and layers_*.npz in one place
python compare.py result_machine-a.json result_machine-b.json
```

The model (about 1.2 GB) is downloaded on first run. A full run takes a few
minutes on a GPU and up to a quarter of an hour on a laptop CPU. For a quick
look, `--prompts 2 --tokens 8` finishes in well under a minute.

### With only one machine

You do not need a second machine. The repository already carries the
fingerprints of two of them, so one run on yours is enough:

```bash
python same_bits.py --label mine
python compare.py result_mine.json results/result_rtx5090.json
```

Unless your machine is an RTX 5090 on the same PyTorch build, `default` should
disagree and `consistent` should match. The second one is the interesting
result: two machines that never met, agreeing on every bf16 value.

With a GPU in the same box, you can also compare the two devices directly:

```bash
python same_bits.py --label mine-cpu
python same_bits.py --label mine-gpu --device cuda
python compare.py result_mine-cpu.json result_mine-gpu.json
```

**What does not work:** changing only the thread count on the same device. I
tried, expecting the summation order to shift; at this model size the matrices
are too small for the library to split the reductions differently, and the two
runs come out bit-identical in every mode. Batch size is the lever the
literature uses, and this bench runs one prompt at a time.

## Why the two modes differ

Two independent things make a machine's arithmetic its own.

**The order of the additions.** A sum of floating-point numbers depends on the
order in which they are added, and every library picks the order that suits its
hardware, its tile sizes, and its batch size. This one is well known, and
several inference engines now ship a deterministic mode that pins it down.

**The rounding of the functions.** `exp`, `silu`, `gelu`, `rsqrt` and friends
are approximations, and the approximation differs from one implementation to
the next. Two libraries can round the same input to two different bf16 values,
and both are considered correct, because no standard requires these functions
to be correctly rounded.

Pinning down only one of the two is not enough to make two machines agree. The
`consistent` mode in this repository pins down both, which is why its
fingerprint matches across machines.

## What this repository is not

The `consistent` mode here is a **reference implementation, written to be
obviously correct rather than fast**. It computes in float64 and rounds. On the
RTX 5090 it took 23.9 s where the default path took 4.9 s, so roughly five
times the cost. Nobody should serve traffic this way.

Correctly rounded activation functions *can* be made to run at a few percent
overhead instead of several hundred. That work is described in a technical note
— [doi:10.5281/zenodo.25204667](https://doi.org/10.5281/zenodo.25204667) — and
the kernels themselves are not open source. If that is what you need, the
measurements and the contact details are at
**[exactkernels.com](https://exactkernels.com)**.

## Scope, honestly

One model, one size, two machines, one afternoon. The numbers above are what
was measured, not a general law. A second run on 2026-12-14 between an RTX 5090
and a different 16-core CPU gave 4 differing texts out of 12 and 87.65 % at the
last layer, which suggests the effect is a property of the model and the
arithmetic rather than of one particular pair of machines — but two pairs is
still two pairs.

If you run it on hardware I have not tried, I would like to hear what you get,
and especially so if `consistent` mode ever disagrees across two machines.
That would be either a bug or something interesting.

## Context

Reproducible inference became an active subject in 2025 and 2026: batch
invariant kernels, deterministic modes in vLLM and SGLang, and a steady run of
papers on bit-exact inference across hardware. Most of that work addresses the
order of the additions. This bench exists because the other half — whether the
functions themselves are correctly rounded — is easy to overlook and easy to
measure.

It turns out to be more than a theoretical concern. The exact GELU is almost
always written `0.5*x*(1 + erf(x/sqrt(2)))`, and in the negative tail the
bracket cancels: once `erf` rounds to exactly −1 the sum is exactly 0 and the
result collapses to zero while the true value is still representable. The same
expression is in seven independent engines — llama.cpp, Candle, MLX, vLLM,
SGLang, ncnn and MNN — and in at least one of them the copying is documented in
the source itself. The position of the cliff is set by the precision the
arithmetic is carried out in: x = −5.5425944 in float32, but x = −3.109375 in
bfloat16, which is one input in 1,067 drawn from a standard normal.

The fix is merged in llama.cpp
([ggml-org/llama.cpp#35117](https://github.com/ggml-org/llama.cpp/pull/35117))
and proposed at Candle
([huggingface/candle#4304](https://github.com/huggingface/candle/pull/4304)).
Counts per format and the source path in each engine:
[doi:10.5281/zenodo.25451707](https://doi.org/10.5281/zenodo.25451707).

The same cancellation is in the tanh form, which is the one that ships: the
default `gelu` of llama.cpp, PyTorch's `approximate='tanh'`, HuggingFace's
`gelu_new` and vLLM's `gelu_tanh_and_mul`. It gives up earlier — zero below
x = −5.1875 in bfloat16 against −5.5625 for the exact form, one input in
9.4 million from a standard normal against one in 75 million. Measured on two
vendors over all 4,278,190,082 float32 inputs, the counts of wrong bfloat16
results differ by 56 out of 10,192,928: the error comes from the arithmetic,
not from the chip. Fix proposed
([ggml-org/llama.cpp#35318](https://github.com/ggml-org/llama.cpp/pull/35318)),
measurements: [doi:10.5281/zenodo.25488432](https://doi.org/10.5281/zenodo.25488432).

One derivative along, the same mechanism reaches training. The tanh form of
GELU differentiates through 1 − tanh²(u), and the rule that PyTorch and
TensorFlow use, evaluated in float32, makes the gradient wrong by 100 % below
x = −5.160, where a stable form holds down to x = −10.685. Factoring the
bracket as (1 − y)(1 + y), as MLX and the default path of JAX do, changes
nothing: the loss happens inside `tanhf`. The stable form is not new — JAX
publishes it, behind a flag that is off by default — and on a CPU it is
cheaper, not dearer:
[doi:10.5281/zenodo.25571931](https://doi.org/10.5281/zenodo.25571931).

## Technical notes

Each note is on Zenodo with a DOI. The links point at the concept record, so
they always open the latest version.

| Date | Note | DOI |
|---|---|---|
| 14 Dec 2026 | Correctly rounded bfloat16 exponentials and activations at near-native speed on a GPU, verified exhaustively | [10.5281/zenodo.25204667](https://doi.org/10.5281/zenodo.25204667) |
| 19 Dec 2026 | A cancellation in the exact GELU of llama.cpp: 11,668,892 float32 inputs repaired | [10.5281/zenodo.25450224](https://doi.org/10.5281/zenodo.25450224) |
| 20 Dec 2026 | One cancellation, seven inference engines: 1 + erf in the exact GELU | [10.5281/zenodo.25451707](https://doi.org/10.5281/zenodo.25451707) |
| 21 Dec 2026 | 1 + tanh in the default GELU: the same cancellation, eight times more exposed | [10.5281/zenodo.25488432](https://doi.org/10.5281/zenodo.25488432) |
| 23 Dec 2026 | Cheaper, not dearer: the 1 − tanh² cancellation in the GELU gradient | [10.5281/zenodo.25571931](https://doi.org/10.5281/zenodo.25571931) |

## Credits and licence

The model is [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) by Alibaba
Cloud, downloaded at run time and not redistributed here. The forward pass in
`same_bits.py` is written from the published architecture.

The method behind the fast kernels is published: *Correctly rounded bfloat16
exponentials and activations at near-native speed on a GPU, verified
exhaustively*, 14 December 2026, [doi:10.5281/zenodo.25204667](https://doi.org/10.5281/zenodo.25204667).

Code in this repository: MIT, see [LICENSE](LICENSE).

Maher EL HMISSI — [exactkernels.com](https://exactkernels.com) ·
[elhmissi.fr](https://elhmissi.fr)
