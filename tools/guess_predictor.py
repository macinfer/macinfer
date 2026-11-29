"""Fits the expert guess predictor of DeepSeek-V4 from recorded router inputs (ADR-064).

Run it from the repository root, after a record with router inputs, with no model process
running (it reads about 4 GB):

    build/release/bench/bench_v4_dspark record models/deepseek-v4-flash-0731 RECORD --ffn-inputs
    uv run tools/guess_predictor.py RECORD models/deepseek-v4-flash-0731/macinfer

During the hand-off of layer m - 1, the prefetch guesses the experts of layer m: it runs a
matrix of layer m on the router input of layer m - 1, x[m - 1]. Without a predictor, that
matrix is layer m's own router, G[m]. But the router of layer m reads x[m], and layer m - 1's
experts and layer m's attention change x on the way. This script fits a correction D[m] by
ridge regression on the recorded positions:

    D[m] = argmin |x[m] G[m]^T - x[m - 1] (G[m] + D[m])^T|^2 + lambda |D[m]|^2

so that x[m - 1] (G[m] + D[m])^T comes close to the logits that the router of layer m will
compute. It writes G[m] + D[m] in BF16 to <repack>/predictor.safetensors, as
"layers.<m>.guess.weight" [experts][hidden], for each scored layer m after the first. The GPU
runner loads the file when it is there. The router's own weights stay as they are.

--check first scores the fit on held-out prompts: four folds by prompt, each fitted on the
other prompts. It prints the recall@4 of the exact top experts on decode tokens, without and
with the predictor. On 16 chat answers (5,446 positions) it went from 55.4% to 58.1%.
"""

import argparse
import json
import pathlib
import sys

import ml_dtypes
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_config(repack: pathlib.Path) -> dict:
    """The model's config.json, from the model folder above the repack."""
    return json.loads((repack.parent / "config.json").read_text())


def score(logits: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """sqrt(softplus(logits)) + bias: the router's ranking (scoring_func sqrtsoftplus)."""
    return np.sqrt(np.logaddexp(0.0, logits)) + bias


def recall(pred: np.ndarray, true: np.ndarray, k: int, top: int) -> tuple[int, int]:
    """Hits of the exact top experts among the predicted k best, and the number of experts."""
    guess = np.argpartition(-pred, k, axis=1)[:, :k]
    real = np.argpartition(-true, top, axis=1)[:, :top]
    hits = sum(len(set(g) & set(r)) for g, r in zip(guess, real))
    return hits, real.size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("record", type=pathlib.Path, help="a bench_v4_dspark record with --ffn-inputs")
    parser.add_argument("repack", type=pathlib.Path, help="the repack folder of the model")
    parser.add_argument("--lam", type=float, default=1000.0, help="the ridge strength (default 1000)")
    parser.add_argument("--check", action="store_true", help="score four held-out folds first")
    options = parser.parse_args()

    config = load_config(options.repack)
    layers = config["num_hidden_layers"]
    first = config["num_hash_layers"]  # the first scored layer
    top = config["num_experts_per_tok"]
    if config.get("scoring_func") != "sqrtsoftplus":
        sys.exit("the score function of this script is sqrtsoftplus")
    rows = [json.loads(line) for line in (options.record / "index.jsonl").read_text().splitlines()]
    files = [safe_open(options.record / f"{row['id']}.safetensors", "np") for row in rows]
    if any("ffn_inputs" not in f.keys() for f in files):
        sys.exit("the record has no ffn_inputs: record it with --ffn-inputs")
    prompt = np.concatenate([np.full(f.get_slice("ffn_inputs").get_shape()[0], n)
                             for n, f in enumerate(files)])
    decode = np.concatenate([np.arange(f.get_slice("ffn_inputs").get_shape()[0]) >= row["prompt_tokens"]
                             for f, row in zip(files, rows)])
    print(f"{len(prompt)} positions of {len(files)} prompts, {int(decode.sum())} of them decoded")

    def inputs(layer: int) -> np.ndarray:
        """The router input of one layer at every position: [positions][hidden], float64."""
        return np.concatenate([f.get_slice("ffn_inputs")[:, layer, :] for f in files]).astype(np.float64)

    fixed = safe_open(options.repack / "fixed.safetensors", "np")

    def fit(x_prev: np.ndarray, residual: np.ndarray) -> np.ndarray:
        """The ridge correction D^T: [hidden][experts]."""
        gram = x_prev.T @ x_prev
        gram[np.diag_indices_from(gram)] += options.lam
        return np.linalg.solve(gram, x_prev.T @ residual)

    out = {}
    totals = np.zeros(3)
    x_next = inputs(first - 1)
    for m in range(first, layers):
        x_prev, x_next = x_next, inputs(m)
        gate = fixed.get_tensor(f"layers.{m}.ffn.gate.weight").astype(np.float64)
        bias = fixed.get_tensor(f"layers.{m}.ffn.gate.bias").astype(np.float64)
        z_true = x_next @ gate.T
        z_guess = x_prev @ gate.T
        if options.check:
            pred = np.zeros_like(z_true)
            for fold in range(4):
                train, test = prompt % 4 != fold, prompt % 4 == fold
                delta = fit(x_prev[train], z_true[train] - z_guess[train])
                pred[test] = z_guess[test] + x_prev[test] @ delta
            true = score(z_true[decode], bias)
            before, count = recall(score(z_guess[decode], bias), true, 4, top)
            after, _ = recall(score(pred[decode], bias), true, 4, top)
            totals += (before, after, count)
        delta = fit(x_prev, z_true - z_guess)
        out[f"layers.{m}.guess.weight"] = (gate + delta.T).astype(np.float32).astype(ml_dtypes.bfloat16)
        print(f"  layer {m} fitted", end="\r", flush=True)
    print()
    if options.check:
        print(f"held out, recall@4 of the exact top {top} on decode tokens: "
              f"{100 * totals[0] / totals[2]:.1f}% today, {100 * totals[1] / totals[2]:.1f}% with "
              "the predictor")
    metadata = {"format": "macinfer guess predictor", "version": "1", "lambda": f"{options.lam:g}",
                "positions": str(len(prompt)), "prompts": str(len(files))}
    path = options.repack / "predictor.safetensors"
    save_file(out, str(path), metadata=metadata)
    size = sum(v.nbytes for v in out.values())
    print(f"wrote {path}: {len(out)} layers, {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
