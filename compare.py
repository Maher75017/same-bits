# -*- coding: utf-8 -*-
"""Put two fingerprints side by side.

    python compare.py result_my-laptop.json result_my-gpu.json

For each mode it reports, per prompt and per layer, how many bf16 values differ,
which layer is the first one touched, and how many generated texts came out
different.
"""
import argparse
import json
import os
import sys

import numpy as np


def rule(title):
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


def load_run(path):
    with open(path) as fh:
        res = json.load(fh)
    layers_path = path.replace("result_", "layers_").replace(".json", ".npz")
    layers = np.load(layers_path) if os.path.exists(layers_path) else None
    if layers is None:
        print(f"note: {os.path.basename(layers_path)} not found; "
              f"comparing texts only for this run.")
    return res, layers


def describe(info):
    bits = [info.get("device", "?")]
    if info.get("device_name"):
        bits.append(info["device_name"])
    bits.append(f"torch {info.get('torch', '?')}")
    if info.get("device") == "cpu":
        bits.append(f"{info.get('threads_pytorch', '?')} threads")
    return ", ".join(str(b) for b in bits)


def same_setup(a, b):
    """True when both runs describe the same hardware and software setup."""
    keys = ("device", "device_name", "torch", "cuda", "threads_pytorch")
    return all(a.get(k) == b.get(k) for k in keys)


def compare_mode(mode, res_a, res_b, lay_a, lay_b, label_a, label_b):
    ma = res_a["modes"].get(mode)
    mb = res_b["modes"].get(mode)
    if not ma or not mb:
        print(f"\n[{mode}] missing from one of the two runs, skipped.")
        return
    if "error" in ma or "error" in mb:
        print(f"\n[{mode}] failed in one of the two runs, skipped.")
        return

    print(f"\n--- mode: {mode} ---")
    same_fp = ma["fingerprint"] == mb["fingerprint"]
    print(f"  overall fingerprint   {label_a}: {ma['fingerprint'][:16]}")
    print(f"                        {label_b}: {mb['fingerprint'][:16]}")
    print(f"  -> {'IDENTICAL' if same_fp else 'DIFFERENT'}")

    n_text = sum(1 for x, y in zip(ma["texts"], mb["texts"]) if x != y)
    print(f"  generated texts that differ: {n_text} of {len(ma['texts'])}")

    if lay_a is None or lay_b is None:
        return

    n_prompts = min(res_a["info"]["prompts"], res_b["info"]["prompts"])
    first_touched = None
    per_layer = {}
    for p in range(n_prompts):
        layer = 0
        while True:
            key = f"{mode}|{p}|{layer}"
            if key not in lay_a or key not in lay_b:
                break
            va, vb = lay_a[key], lay_b[key]
            if va.shape == vb.shape:
                differing = int((va != vb).sum())
                total = int(va.size)
                per_layer.setdefault(layer, [0, 0])
                per_layer[layer][0] += differing
                per_layer[layer][1] += total
                if differing and first_touched is None:
                    first_touched = layer
            layer += 1

    if not per_layer:
        return
    if first_touched is None:
        print("  no layer differs: every bf16 value matches, everywhere.")
        return

    print(f"  first layer touched: {first_touched}")
    last = max(per_layer)
    for layer in sorted(per_layer):
        if layer in (first_touched, last) or layer % 7 == 0:
            d, t = per_layer[layer]
            print(f"    layer {layer:>2}: {d:>9} of {t:>9} values differ "
                  f"({100.0 * d / t:5.2f} %)")


def main():
    ap = argparse.ArgumentParser(description="Compare two fingerprints.")
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    a = ap.parse_args()

    for path in (a.run_a, a.run_b):
        if not os.path.exists(path):
            sys.exit(f"file not found: {path}")

    res_a, lay_a = load_run(a.run_a)
    res_b, lay_b = load_run(a.run_b)
    info_a, info_b = res_a["info"], res_b["info"]
    label_a, label_b = info_a["label"], info_b["label"]

    if same_setup(info_a, info_b):
        headline = f"SAME SETUP: {label_a} vs {label_b}"
    else:
        headline = f"DIFFERENT SETUPS: {label_a} vs {label_b}"
    rule(headline)
    print(f"  {label_a:<16} {describe(info_a)}")
    print(f"  {label_b:<16} {describe(info_b)}")

    if info_a.get("model") != info_b.get("model"):
        print("\nWARNING: the two runs used different models. "
              "The comparison below is meaningless.")

    modes = [m for m in res_a["modes"] if m in res_b["modes"]]
    for mode in modes:
        compare_mode(mode, res_a, res_b, lay_a, lay_b, label_a, label_b)

    rule("How to read this")
    print("""  In `default` mode, two different machines usually disagree: the
  divergence starts in an early layer and grows with depth, and some of the
  generated texts end up different.

  In `consistent` mode the two runs should produce the same overall
  fingerprint. If they do, the two machines agreed on every bf16 value, in
  every layer, for every prompt.

  A difference in `consistent` mode is worth reporting as an issue.""")


if __name__ == "__main__":
    main()
