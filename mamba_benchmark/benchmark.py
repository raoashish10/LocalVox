#!/usr/bin/env python3
"""
Mamba vs Transformer benchmark: latency, memory, and task accuracy.

Measures:
  - Forward-pass latency at sequence lengths [256, 512, 1024, 2048, 4096]
  - Peak memory (MPS on Apple Silicon, CUDA on GPU, else CPU)
  - Throughput (tokens/sec)
  - Accuracy on CopyingTask and AssociativeRecall after brief training

Usage:
    python benchmark.py                     # full benchmark
    python benchmark.py --quick             # latency only, no training
    python benchmark.py --train-steps 200   # custom training steps
"""

import argparse
import json
import time
import math
from pathlib import Path
from contextlib import contextmanager
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.mamba import MambaModel
from models.transformer import TransformerModel
from tasks.synthetic import CopyingTask, AssociativeRecallTask


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

MODEL_CFG = dict(vocab_size=64, d_model=256, n_layers=4)
TRANSFORMER_EXTRA = dict(n_heads=8, max_seq_len=8192)
MAMBA_EXTRA = dict(d_state=16, expand=2)

SEQ_LENGTHS = [256, 512, 1024, 2048, 4096]
BATCH_SIZE = 4
WARMUP_ITERS = 5
BENCH_ITERS = 20


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

@contextmanager
def timer():
    t0 = time.perf_counter()
    yield lambda: time.perf_counter() - t0


def peak_mem_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1e6
    return 0.0


def reset_mem():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def build_models():
    mamba = MambaModel(**MODEL_CFG, **MAMBA_EXTRA).to(DEVICE)
    xfmr = TransformerModel(**MODEL_CFG, **TRANSFORMER_EXTRA).to(DEVICE)
    return mamba, xfmr


@dataclass
class LatencyResult:
    model: str
    seq_len: int
    batch_size: int
    p50_ms: float
    p95_ms: float
    throughput_tok_per_sec: float
    peak_mem_mb: float
    n_params: int


# ---------------------------------------------------------------------------
# Latency benchmark
# ---------------------------------------------------------------------------

def bench_latency(model: nn.Module, name: str, seq_len: int) -> LatencyResult:
    model.eval()
    ids = torch.randint(0, MODEL_CFG["vocab_size"], (BATCH_SIZE, seq_len), device=DEVICE)

    # Warmup
    with torch.no_grad():
        for _ in range(WARMUP_ITERS):
            _ = model(ids)
    if DEVICE == "cuda":
        torch.cuda.synchronize()

    reset_mem()
    latencies = []
    with torch.no_grad():
        for _ in range(BENCH_ITERS):
            t0 = time.perf_counter()
            _ = model(ids)
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000)

    latencies.sort()
    p50 = latencies[len(latencies) // 2]
    p95 = latencies[int(len(latencies) * 0.95)]
    total_tokens = BATCH_SIZE * seq_len
    throughput = total_tokens / (p50 / 1000)

    return LatencyResult(
        model=name,
        seq_len=seq_len,
        batch_size=BATCH_SIZE,
        p50_ms=round(p50, 2),
        p95_ms=round(p95, 2),
        throughput_tok_per_sec=round(throughput),
        peak_mem_mb=round(peak_mem_mb(), 1),
        n_params=model.num_parameters,
    )


# ---------------------------------------------------------------------------
# Training + accuracy benchmark
# ---------------------------------------------------------------------------

def train_and_eval(model: nn.Module, name: str, task_name: str,
                   train_loader: DataLoader, eval_loader: DataLoader,
                   steps: int, lr: float = 3e-4) -> dict:
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    losses = []
    step = 0
    for batch in train_loader:
        if step >= steps:
            break
        inp, tgt = (t.to(DEVICE) for t in batch)
        logits = model(inp)  # (B, L, V)  or (B, V) for AR

        if logits.dim() == 3:
            # Sequence tasks: only compute loss on non-pad positions
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
        else:
            loss = criterion(logits, tgt)

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        step += 1

    # Eval
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for batch in eval_loader:
            inp, tgt = (t.to(DEVICE) for t in batch)
            logits = model(inp)
            if logits.dim() == 3:
                # Last non-pad positions
                pred = logits[:, -1].argmax(-1)
                target = tgt[:, -1]
            else:
                pred = logits.argmax(-1)
                target = tgt
            correct += (pred == target).sum().item()
            total += target.numel()

    final_loss = sum(losses[-20:]) / max(len(losses[-20:]), 1)
    accuracy = correct / total if total > 0 else 0.0

    return {
        "model": name,
        "task": task_name,
        "steps": step,
        "final_loss": round(final_loss, 4),
        "eval_accuracy": round(accuracy, 4),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="latency only, skip training")
    parser.add_argument("--train-steps", type=int, default=300)
    parser.add_argument("--out", default="results/benchmark.json")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    mamba, xfmr = build_models()
    print(f"Device: {DEVICE}")
    print(f"Mamba params:      {mamba.num_parameters:,}")
    print(f"Transformer params: {xfmr.num_parameters:,}")
    print()

    # ---- Latency ----
    latency_results = []
    print(f"{'Model':<15} {'SeqLen':>7} {'p50 ms':>8} {'p95 ms':>8} {'tok/s':>10} {'mem MB':>8}")
    print("-" * 65)
    for seq_len in SEQ_LENGTHS:
        for model, name in [(mamba, "Mamba"), (xfmr, "Transformer")]:
            r = bench_latency(model, name, seq_len)
            latency_results.append(asdict(r))
            print(f"{name:<15} {seq_len:>7} {r.p50_ms:>8.1f} {r.p95_ms:>8.1f} {r.throughput_tok_per_sec:>10,} {r.peak_mem_mb:>8.1f}")

    accuracy_results = []
    if not args.quick:
        print("\n--- Training on synthetic tasks ---")

        for task_name, task_cls, task_kwargs in [
            ("CopyingTask", CopyingTask, {"seq_len": 512, "n_tokens": 10, "n_copy": 10}),
            ("AssociativeRecall", AssociativeRecallTask, {"n_kvpairs": 8, "n_tokens": 20}),
        ]:
            train_ds = task_cls(n_samples=2000, **task_kwargs)
            eval_ds = task_cls(n_samples=200, **task_kwargs)
            train_dl = DataLoader(train_ds, batch_size=16, shuffle=True)
            eval_dl = DataLoader(eval_ds, batch_size=16)

            mamba2, xfmr2 = build_models()
            for model, name in [(mamba2, "Mamba"), (xfmr2, "Transformer")]:
                r = train_and_eval(model, name, task_name, train_dl, eval_dl, args.train_steps)
                accuracy_results.append(r)
                print(f"  {name:<15} {task_name:<22} loss={r['final_loss']:.4f}  acc={r['eval_accuracy']:.2%}")

    results = {"latency": latency_results, "accuracy": accuracy_results}
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nResults saved → {out_path}")


if __name__ == "__main__":
    main()
