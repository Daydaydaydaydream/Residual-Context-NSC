"""Train matched FFN-order decoder models on official, local WikiText-2 splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))
sys.path.insert(0, str(ROOT / "src"))

from benchmark import attention, score_stacks  # noqa: E402

D_MODEL = 384
HEADS = 6
VOCAB = 16_384
SEEDS = (42, 43, 44)
WIDE_FIRST = (2048, 2048, 2048, 1024, 1024, 1024)
SHUFFLED = list(WIDE_FIRST)
random.Random(20261201).shuffle(SHUFFLED)
ORDERS = {
    "wide-first": WIDE_FIRST,
    "narrow-first": WIDE_FIRST[::-1],
    "random": tuple(SHUFFLED),
}
assert len(set(ORDERS.values())) == 3


class Block(nn.Module):
    """Post-LN decoder block with causal self-attention and a ReLU FFN."""

    def __init__(self, inner):
        super().__init__()
        self.qkv = nn.Linear(D_MODEL, 3 * D_MODEL)
        self.proj = nn.Linear(D_MODEL, D_MODEL)
        self.attention_norm = nn.LayerNorm(D_MODEL)
        self.ffn_norm = nn.LayerNorm(D_MODEL)
        self.ffn = nn.Sequential(
            nn.Linear(D_MODEL, inner), nn.ReLU(), nn.Linear(inner, D_MODEL)
        )

    def forward(self, x):
        batch, seq, width = x.shape
        qkv = self.qkv(x).reshape(batch, seq, 3, HEADS, width // HEADS)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = self.attention_norm(x + self.proj(attended.transpose(1, 2).reshape_as(x)))
        return self.ffn_norm(x + self.ffn(x))


class Decoder(nn.Module):
    """Decoder with a tied embedding and vocabulary output matrix."""

    def __init__(self, order, length, seed):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, D_MODEL)
        self.position = nn.Embedding(length, D_MODEL)
        self.blocks = nn.ModuleList(Block(inner) for inner in order)
        per_width = Counter()

        def initialize(module, stream):
            generator = torch.Generator().manual_seed(seed * 100_000 + stream)
            with torch.no_grad():
                for component in module.modules():
                    if isinstance(component, (nn.Linear, nn.Embedding)):
                        component.weight.normal_(0, 0.02, generator=generator)
                        if (
                            isinstance(component, nn.Linear)
                            and component.bias is not None
                        ):
                            component.bias.zero_()

        initialize(self.embedding, 1)
        initialize(self.position, 2)
        for depth, (width, block) in enumerate(zip(order, self.blocks)):
            initialize(block.qkv, 10 + 2 * depth)
            initialize(block.proj, 11 + 2 * depth)
            # Match FFN initial tensors by width and occurrence across the three orders.
            initialize(block.ffn, width + per_width[width])
            per_width[width] += 1

    def forward(self, ids):
        x = self.embedding(ids) + self.position(
            torch.arange(ids.shape[1], device=ids.device)
        )
        for block in self.blocks:
            x = block(x)
        return F.linear(x, self.embedding.weight)


def read_splits(directory, *, pilot):
    """Read official tokenized WikiText-2 files and fit the vocabulary on train only."""
    texts, hashes = {}, {}
    for split in ("train",) if pilot else ("train", "valid", "test"):
        path = directory / f"wiki.{split}.tokens"
        data = path.read_bytes()
        hashes[split] = hashlib.sha256(data).hexdigest()
        texts[split] = data.decode("utf-8").splitlines()
    counts = Counter(word for line in texts["train"] for word in line.split())
    ordered = sorted(counts, key=lambda word: (-counts[word], word))
    vocabulary = {
        word: i
        for i, word in enumerate(
            (word for word in ordered if word not in {"<unk>", "<eos>"}), start=2
        )
        if i < VOCAB
    }
    if len(vocabulary) != VOCAB - 2:
        raise ValueError("Training split does not support the fixed vocabulary size")
    encoded = {}
    for split, lines in texts.items():
        ids = []
        for line in lines:
            if line.strip():
                ids.extend(vocabulary.get(word, 0) for word in line.split())
                ids.append(1)
        encoded[split] = torch.tensor(ids, dtype=torch.long)
    return encoded, hashes


@torch.inference_mode()
def perplexity(model, data, length, batch_size, dtype):
    """Compute token-weighted perplexity with fixed, nonoverlapping windows."""
    model.eval()
    nll = 0.0
    starts = list(range(0, len(data) - 1, length))
    for index in range(0, len(starts), batch_size):
        windows = starts[index : index + batch_size]
        pieces = [data[start : start + length + 1] for start in windows]
        padded = nn.utils.rnn.pad_sequence(pieces, batch_first=True, padding_value=-100)
        inputs = padded[:, :-1].clamp_min(0).to("cuda")
        labels = padded[:, 1:].to("cuda")
        with torch.autocast("cuda", dtype=dtype):
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.flatten(0, 1), labels.flatten(), reduction="sum"
            )
        nll += loss.item()
    model.train()
    return math.exp(nll / (len(data) - 1))


def run(order, seed, datasets, args, dtype, *, pilot):
    """Run one fixed schedule, or time 100 steps without evaluating held-out PPL."""
    steps, length, batch = (100 if pilot else args.steps), args.context, args.batch_size
    torch.manual_seed(seed)
    model = Decoder(order, length, seed).cuda()
    count = sum(parameter.numel() for parameter in model.parameters())
    if not 15_000_000 <= count <= 20_000_000:
        raise ValueError(f"Parameter budget exceeded: {count}")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=dtype == torch.float16, init_scale=256.0
    )
    generator = torch.Generator().manual_seed(seed)
    offsets = torch.arange(length + 1)
    train = datasets["train"]
    learning_curve = []
    warmup = min(100, max(1, steps // 10))
    torch.cuda.synchronize()
    started = time.perf_counter()
    eval_seconds = 0.0
    for step in range(1, steps + 1):
        coef = (
            step / warmup
            if step <= warmup
            else 0.1
            + 0.9 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup))) / 2
        )
        optimizer.param_groups[0]["lr"] = 3e-4 * coef
        starts = torch.randint(len(train) - length, (batch,), generator=generator)
        ids = train[starts[:, None] + offsets].to("cuda")
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype):
            logits = model(ids[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(loss) or not torch.isfinite(norm):
            raise RuntimeError(
                f"Nonfinite update at step {step}; aborting the matched suite"
            )
        scaler.step(optimizer)
        scaler.update()
        if not pilot and (step == steps or step % args.eval_every == 0):
            eval_start = time.perf_counter()
            valid = perplexity(model, datasets["valid"], length, batch, dtype)
            eval_seconds += time.perf_counter() - eval_start
            learning_curve.append({"step": step, "valid_ppl": valid})
    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - started - eval_seconds
    result = {
        "seed": seed,
        "widths": order,
        "parameters": count,
        "steps": steps,
        "train_tokens": steps * batch * length,
        "train_seconds": train_seconds,
    }
    if not pilot:
        result["validation_curve"] = learning_curve
        result["valid_ppl"] = learning_curve[-1]["valid_ppl"]
        result["test_ppl"] = perplexity(model, datasets["test"], length, batch, dtype)
    return result


def summarize(runs):
    """Report seed-level rows, sample SD and within-seed PPL deltas."""
    aggregates, paired = {}, {}
    for metric in ("valid_ppl", "test_ppl"):
        aggregates[metric] = {
            name: {
                "mean": statistics.mean(row[metric] for row in rows),
                "sd": statistics.stdev(row[metric] for row in rows),
            }
            for name, rows in runs.items()
        }
        paired[metric] = {}
        for comparator in ("narrow-first", "random"):
            left, right = runs["wide-first"], runs[comparator]
            assert [r["seed"] for r in left] == [r["seed"] for r in right]
            delta = {a["seed"]: a[metric] - b[metric] for a, b in zip(left, right)}
            paired[metric][f"wide-first minus {comparator}"] = {
                "by_seed": delta,
                "mean": statistics.mean(delta.values()),
                "sd": statistics.stdev(delta.values()),
            }
    return aggregates, paired


def describe(context):
    """Compute parameter counts and structure-only predictions without any data."""
    counts = {
        name: sum(p.numel() for p in Decoder(order, context, SEEDS[0]).parameters())
        for name, order in ORDERS.items()
    }
    assert len(set(counts.values())) == 1
    assert 15_000_000 <= next(iter(counts.values())) <= 20_000_000
    scores = {
        name: score_stacks(
            [[(D_MODEL, f, attention(D_MODEL, D_MODEL, D_MODEL, HEADS)) for f in order]]
        )
        for name, order in ORDERS.items()
    }
    rankings = {
        method: [
            [name for name in ORDERS if scores[name][method] == value]
            for value in sorted(
                {entry[method] for entry in scores.values()}, reverse=True
            )
        ]
        for method in next(iter(scores.values()))
    }
    return {
        "width_orders": ORDERS,
        "parameter_counts": counts,
        "predicted_scores": scores,
        "predicted_rankings": rankings,
    }


def main():
    """Run a pilot or all nine matched trainings on an explicitly fixed step budget."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("describe", "pilot", "train"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--precision", choices=("bf16", "fp16"), default="bf16")
    args = parser.parse_args()
    if args.context < 1:
        parser.error("--context must be positive")
    if args.mode == "describe":
        print(json.dumps(describe(args.context), indent=2, allow_nan=False))
        return
    if args.data_dir is None or args.output is None:
        parser.error("pilot and train require --data-dir and --output")
    pilot = args.mode == "pilot"
    if min(args.context, args.batch_size, args.eval_every) < 1 or (
        not pilot and (args.steps is None or args.steps < 2)
    ):
        parser.error(
            "Training requires a fixed --steps >= 2 and positive batch/eval settings"
        )
    if args.output.exists():
        parser.error("Refusing to overwrite an experiment result")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if not torch.cuda.is_available():
        parser.error(
            "A CUDA device is required for the mixed-precision timing/training protocol"
        )
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        parser.error(
            "This CUDA device does not support bf16; rerun the pilot with fp16"
        )
    torch.use_deterministic_algorithms(True)
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    datasets, hashes = read_splits(args.data_dir, pilot=pilot)
    if any(len(values) <= args.context for values in datasets.values()):
        parser.error("An official split is shorter than one context")
    runs = {}
    for name, order in ORDERS.items():
        runs[name] = []
        for seed in SEEDS[:1] if pilot else SEEDS:
            run_args = run(order, seed, datasets, args, dtype, pilot=pilot)
            runs[name].append(run_args)
            print(name, seed, json.dumps(run_args), flush=True)
    assert len({row["parameters"] for rows in runs.values() for row in rows}) == 1
    payload = {
        "protocol": args.mode,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "data_sha256": hashes,
        "precision": args.precision,
        "context": args.context,
        "batch": args.batch_size,
        "eval_every": args.eval_every,
        "runs": runs,
    }
    if pilot:
        payload["seconds_per_step_by_order"] = {
            name: rows[0]["train_seconds"] / 100 for name, rows in runs.items()
        }
        payload["projected_training_seconds_per_step_budget_for_nine_runs"] = 3 * sum(
            payload["seconds_per_step_by_order"].values()
        )
    else:
        payload["aggregate"], payload["paired_deltas"] = summarize(runs)
        payload.update(describe(args.context))
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
