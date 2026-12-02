"""Train matched FFN-order decoder models on WikiText-2 with CUDA, MPS or CPU."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))
sys.path.insert(0, str(ROOT / "src"))

from benchmark import attention, score_stacks  # noqa: E402

D_MODEL = 384
HEADS = 6
VOCAB = 16_384
SEEDS = (42, 43, 44)
PILOT_STEPS = 100
DEFAULT_CACHE = ROOT / "work" / "datasets" / "wikitext-2"
HF_MIRROR = "https://hf-mirror.com"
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

    def forward(self, x, causal_mask):
        batch, seq, width = x.shape
        qkv = self.qkv(x).reshape(batch, seq, 3, HEADS, width // HEADS)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if x.device.type == "mps":
            # Basic Metal operators avoid dependence on a fused SDPA backend.
            weights = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
            weights = weights.masked_fill(causal_mask[:seq, :seq], float("-inf"))
            attended = weights.softmax(dim=-1) @ v
        else:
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
        self.register_buffer(
            "causal_mask",
            torch.ones(length, length, dtype=torch.bool).triu(1),
            persistent=False,
        )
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
            x = block(x, self.causal_mask)
        return F.linear(x, self.embedding.weight)


def select_device(requested, precision):
    """Resolve a backend and its supported precision without silent explicit fallback."""
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    name = (
        next(k for k, enabled in available.items() if enabled)
        if requested == "auto"
        else requested
    )
    if not available[name]:
        raise ValueError(
            f"Requested device {name!r} is unavailable in this PyTorch process"
        )
    if name != "cuda":
        if precision not in ("auto", "fp32"):
            raise ValueError(f"{name} supports only fp32 in this experiment")
        return torch.device(name), "fp32", None
    if precision == "auto":
        precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("CUDA bf16 is unavailable; select auto or fp16")
    return (
        torch.device("cuda"),
        precision,
        {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": None,
        }[precision],
    )


def seed_everything(seed, device):
    """Seed host libraries and the selected accelerator."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    elif device.type == "mps":
        torch.mps.manual_seed(seed)


def synchronize(device):
    """Wait for queued accelerator work before taking a wall-clock timestamp."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def amp_context(device, dtype):
    """Only CUDA uses autocast; CPU and MPS run ordinary float32 operations."""
    return (
        torch.amp.autocast("cuda", dtype=dtype)
        if device.type == "cuda" and dtype
        else nullcontext()
    )


def transfer(tensor, device):
    """Use asynchronous pinned-host transfers only for CUDA."""
    return tensor.to(device, non_blocking=device.type == "cuda")


def fetch_wikitext(cache_dir, timeout):
    """Load and persist official WikiText-2 raw splits with a fresh-process mirror retry."""
    snapshot = cache_dir / "wikitext-2-raw-v1"
    if snapshot.is_dir():
        return snapshot
    if importlib.util.find_spec("datasets") is None:
        raise RuntimeError("Install Hugging Face datasets to fetch WikiText-2")
    cache_dir.mkdir(parents=True, exist_ok=True)
    downloader = (
        "from datasets import DownloadConfig, load_dataset; "
        "import sys; "
        "corpus = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', "
        "cache_dir=sys.argv[1], download_config=DownloadConfig(max_retries=0, token=False)); "
        "corpus.save_to_disk(sys.argv[2])"
    )
    initial_endpoint = os.environ.get("HF_ENDPOINT") or "https://huggingface.co"
    last_error = None
    for endpoint in dict.fromkeys((initial_endpoint, HF_MIRROR)):
        print(
            f"Loading Salesforce/wikitext wikitext-2-raw-v1 from {endpoint}", flush=True
        )
        with tempfile.TemporaryDirectory(dir=cache_dir) as temporary:
            target = Path(temporary) / "snapshot"
            env = os.environ.copy()
            env["HF_ENDPOINT"] = endpoint
            # Keep hub and Arrow caches under the experiment cache.
            env["HF_HOME"] = str(cache_dir / "huggingface")
            env["HF_HUB_CACHE"] = str(cache_dir / "huggingface" / "hub")
            env["HF_XET_CACHE"] = str(cache_dir / "huggingface" / "xet")
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        downloader,
                        str(cache_dir / "datasets"),
                        str(target),
                    ],
                    env=env,
                    timeout=timeout,
                    check=True,
                )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                last_error = exc
                print(
                    f"WikiText-2 load failed at {endpoint}: {type(exc).__name__}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            if not snapshot.exists():
                target.rename(snapshot)
            return snapshot
    raise RuntimeError(
        "WikiText-2 could not be loaded from either configured endpoint"
    ) from last_error


def read_splits(directory, *, snapshot, pilot):
    """Encode local official tokenized files or a cached raw Hub dataset."""
    texts, hashes = {}, {}
    splits = ("train",) if pilot else ("train", "valid", "test")
    if snapshot is not None:
        from datasets import load_from_disk

        data = load_from_disk(str(snapshot))
    for split in splits:
        if snapshot is None:
            path = directory / f"wiki.{split}.tokens"
            raw = path.read_bytes()
            texts[split] = raw.decode("utf-8").splitlines()
            hashes[split] = hashlib.sha256(raw).hexdigest()
        else:
            column = data["validation" if split == "valid" else split]["text"]
            texts[split] = column
            digest = hashlib.sha256()
            for line in column:
                raw = line.encode("utf-8")
                digest.update(len(raw).to_bytes(8, "big"))
                digest.update(raw)
            hashes[split] = digest.hexdigest()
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


def training_loader(tokens, length, batch_size, steps, seed, device):
    """Precompute CPU starts so orders share exactly the same sequence of batches."""
    generator = torch.Generator().manual_seed(seed)
    starts = torch.randint(
        len(tokens) - length, (steps * batch_size,), generator=generator
    )
    digest = hashlib.sha256(
        starts.numpy().astype("<i8", copy=False).tobytes()
    ).hexdigest()
    offsets = torch.arange(length + 1)

    def collate(batch):
        return tokens[torch.stack(batch)[:, None] + offsets]

    loader = DataLoader(
        starts,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed),
    )
    return loader, digest


@torch.inference_mode()
def perplexity(model, data, length, batch_size, device, dtype):
    """Compute token-weighted perplexity with fixed, nonoverlapping windows."""
    model.eval()
    nll = 0.0

    def collate(starts):
        return nn.utils.rnn.pad_sequence(
            [data[start : start + length + 1] for start in starts],
            batch_first=True,
            padding_value=-100,
        )

    loader = DataLoader(
        range(0, len(data) - 1, length),
        batch_size=batch_size,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(0),
    )
    for padded in loader:
        padded = transfer(padded, device)
        inputs = padded[:, :-1].clamp_min(0)
        labels = padded[:, 1:]
        with amp_context(device, dtype):
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.flatten(0, 1), labels.flatten(), reduction="sum"
            )
        nll += loss.item()
    model.train()
    return math.exp(nll / (len(data) - 1))


def run(order, seed, datasets, args, device, dtype, *, pilot):
    """Train one order and seed or measure the 100-step training pilot."""
    steps = PILOT_STEPS if pilot else args.steps
    length, batch = args.context, args.batch_size
    seed_everything(seed, device)
    model = Decoder(order, length, seed).to(device)
    count = sum(parameter.numel() for parameter in model.parameters())
    if not 15_000_000 <= count <= 20_000_000:
        raise ValueError(f"Parameter budget exceeded: {count}")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        foreach=False,
    )
    scaler = (
        torch.amp.GradScaler("cuda", init_scale=256.0)
        if device.type == "cuda" and dtype == torch.float16
        else None
    )
    loader, batch_digest = training_loader(
        datasets["train"], length, batch, steps, seed, device
    )
    learning_curve, pilot_losses = [], []
    warmup = min(100, max(1, steps // 10))
    synchronize(device)
    started = time.perf_counter()
    eval_seconds = 0.0
    for step, cpu_ids in enumerate(loader, 1):
        coef = (
            step / warmup
            if step <= warmup
            else 0.1
            + 0.9 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup))) / 2
        )
        optimizer.param_groups[0]["lr"] = 3e-4 * coef
        ids = transfer(cpu_ids, device)
        optimizer.zero_grad(set_to_none=True)
        with amp_context(device, dtype):
            logits = model(ids[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())
        if scaler is None:
            loss.backward()
        else:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
        if not (torch.isfinite(loss.detach()) & torch.isfinite(norm)).item():
            raise RuntimeError(
                f"Nonfinite update at step {step}; aborting the matched suite"
            )
        if scaler is None:
            optimizer.step()
        else:
            scaler.step(optimizer)
            scaler.update()
        if pilot:
            pilot_losses.append(loss.item())
            if step == 1 or step % 10 == 0:
                print(f"  step {step}/{steps}: loss={pilot_losses[-1]:.4f}", flush=True)
        if not pilot and (step == steps or step % args.eval_every == 0):
            synchronize(device)
            eval_start = time.perf_counter()
            valid = perplexity(model, datasets["valid"], length, batch, device, dtype)
            eval_seconds += time.perf_counter() - eval_start
            learning_curve.append({"step": step, "valid_ppl": valid})
            print(f"  step {step}/{steps}: validation PPL={valid:.4f}", flush=True)
    synchronize(device)
    train_seconds = time.perf_counter() - started - eval_seconds
    result = {
        "seed": seed,
        "widths": list(order),
        "parameters": count,
        "steps": steps,
        "train_tokens": steps * batch * length,
        "train_seconds": train_seconds,
        "batch_starts_sha256": batch_digest,
    }
    if pilot:
        result["loss_curve"] = pilot_losses
        result["first_10_mean_loss"] = statistics.mean(pilot_losses[:10])
        result["last_10_mean_loss"] = statistics.mean(pilot_losses[-10:])
    else:
        test_start = time.perf_counter()
        result["validation_curve"] = learning_curve
        result["valid_ppl"] = learning_curve[-1]["valid_ppl"]
        result["test_ppl"] = perplexity(
            model, datasets["test"], length, batch, device, dtype
        )
        result["eval_seconds"] = eval_seconds + time.perf_counter() - test_start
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


def device_label(device):
    """Name the accelerator or host processor recorded in experiment metadata."""
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if sys.platform == "darwin":
        model = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
    else:
        model = platform.processor()
    return f"{device.type.upper()} ({model or platform.machine()})"


def persist(path, payload):
    """Atomically checkpoint JSON and recreate the flat CSV from completed runs."""
    csv_path = path.with_suffix(".csv")
    columns = (
        "order",
        "seed",
        "steps",
        "parameters",
        "train_tokens",
        "train_seconds",
        "eval_seconds",
        "valid_ppl",
        "test_ppl",
        "batch_starts_sha256",
        "first_10_mean_loss",
        "last_10_mean_loss",
    )

    def atomic_write(destination, write):
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=destination.parent, delete=False
        ) as file:
            temp = Path(file.name)
            try:
                write(file)
                file.flush()
                os.fsync(file.fileno())
            except BaseException:
                file.close()
                temp.unlink(missing_ok=True)
                raise
        try:
            temp.replace(destination)
        finally:
            temp.unlink(missing_ok=True)

    def write_csv(file):
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for name, rows in payload["runs"].items():
            writer.writerows({"order": name, **row} for row in rows)

    atomic_write(path, lambda file: json.dump(payload, file, indent=2, allow_nan=False))
    atomic_write(csv_path, write_csv)


def verify_pairing(runs, seeds):
    """Check that completed matched runs used identical budgets and batch indices."""
    for seed in seeds:
        matching = [
            row for rows in runs.values() for row in rows if row["seed"] == seed
        ]
        descriptors = {
            (
                row["steps"],
                row["parameters"],
                row["train_tokens"],
                row["batch_starts_sha256"],
            )
            for row in matching
        }
        if len(descriptors) != 1 or len(matching) != len(ORDERS):
            raise ValueError(
                f"Missing run or mismatched training protocol for seed {seed}"
            )


def main():
    """Fetch data, describe architecture predictions, or run the matched experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("describe", "fetch", "pilot", "train"))
    parser.add_argument(
        "--data-dir", type=Path, help="optional local official tokenized files"
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--download-timeout", type=float, default=180)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--resume", action="store_true", help="resume only an identical saved run"
    )
    parser.add_argument(
        "--steps", type=int, help="fixed training budget or pilot projection budget"
    )
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument(
        "--device", choices=("auto", "cuda", "mps", "cpu"), default="auto"
    )
    parser.add_argument(
        "--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto"
    )
    args = parser.parse_args()
    if (
        min(args.context, args.batch_size, args.eval_every) < 1
        or not math.isfinite(args.download_timeout)
        or args.download_timeout <= 0
    ):
        parser.error(
            "Context, batch size, eval interval and download timeout must be positive"
        )
    if args.mode == "describe":
        print(json.dumps(describe(args.context), indent=2, allow_nan=False))
        return
    if args.mode == "fetch":
        try:
            print(fetch_wikitext(args.cache_dir.resolve(), args.download_timeout))
        except RuntimeError as exc:
            parser.error(str(exc))
        return
    pilot = args.mode == "pilot"
    if args.output is None or args.output.suffix.lower() != ".json":
        parser.error("pilot and train require --output with a .json suffix")
    if (args.steps is not None and args.steps < 2) or (
        not pilot and args.steps is None
    ):
        parser.error("Training requires a fixed --steps >= 2")
    if args.resume and not args.output.exists():
        parser.error("--resume requires an existing output JSON")
    if not args.resume and (
        args.output.exists() or args.output.with_suffix(".csv").exists()
    ):
        parser.error(
            "Refusing to overwrite results; use --resume with the existing JSON"
        )
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        device, precision, dtype = select_device(args.device, args.precision)
    except ValueError as exc:
        parser.error(str(exc))
    name = device_label(device)
    print(f"Device: {name} | precision: {precision}", flush=True)
    torch.use_deterministic_algorithms(True, warn_only=device.type == "mps")
    try:
        snapshot = (
            fetch_wikitext(args.cache_dir.resolve(), args.download_timeout)
            if args.data_dir is None
            else None
        )
        datasets, hashes = read_splits(args.data_dir, snapshot=snapshot, pilot=pilot)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    if any(len(values) <= args.context for values in datasets.values()):
        parser.error("An official split is shorter than one context")
    metadata = {
        "protocol": args.mode,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "device": device.type,
        "device_name": name,
        "torch": str(torch.__version__),
        "dataset": "Salesforce/wikitext:wikitext-2-raw-v1"
        if snapshot
        else "official WikiText-2 tokenized",
        "data_sha256": hashes,
        "precision": precision,
        "context": args.context,
        "batch": args.batch_size,
        "eval_every": args.eval_every,
        "steps": args.steps,
    }
    payload = {
        "metadata": metadata,
        "runs": {order: [] for order in ORDERS},
        "complete": False,
    }
    if args.resume:
        payload = json.loads(args.output.read_text(encoding="utf-8"))
        if payload["metadata"] != metadata:
            parser.error(
                "The saved run uses different arguments, data, source, or backend"
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runs = payload["runs"]
    seeds = SEEDS[:1] if pilot else SEEDS
    for seed in seeds:
        for order_name, order in ORDERS.items():
            if any(row["seed"] == seed for row in runs[order_name]):
                continue
            print(f"Starting {order_name}, seed={seed}", flush=True)
            row = run(order, seed, datasets, args, device, dtype, pilot=pilot)
            runs[order_name].append(row)
            persist(args.output, payload)
            summary = {
                k: v
                for k, v in row.items()
                if k not in ("loss_curve", "validation_curve")
            }
            print(f"Saved {order_name}, seed={seed}: {json.dumps(summary)}", flush=True)
    verify_pairing(runs, seeds)
    if pilot:
        costs = {
            order_name: rows[0]["train_seconds"] / PILOT_STEPS
            for order_name, rows in runs.items()
        }
        factor = 3 * sum(costs.values())
        projection_steps = args.steps if args.steps is not None else 1000
        payload["seconds_per_step_by_order"] = costs
        payload["training_projection"] = {
            "steps_per_run": projection_steps,
            "seconds_for_nine_runs_excluding_evaluation": factor * projection_steps,
            "suggested_steps_within_90min_with_20_percent_headroom": int(
                0.8 * 5400 / factor
            ),
        }
        payload["all_loss_means_decreased"] = all(
            rows[0]["last_10_mean_loss"] < rows[0]["first_10_mean_loss"]
            for rows in runs.values()
        )
        print(
            f"Pilot projection: {json.dumps(payload['training_projection'])}",
            flush=True,
        )
        if not payload["all_loss_means_decreased"]:
            persist(args.output, payload)
            parser.error(
                "At least one pilot loss did not decrease; full training was not validated"
            )
    else:
        payload["aggregate"], payload["paired_deltas"] = summarize(runs)
        payload.update(describe(args.context))
        payload["observed_rankings"] = {
            metric: {
                "by_seed": {
                    seed: sorted(
                        ORDERS,
                        key=lambda order: next(
                            r[metric] for r in runs[order] if r["seed"] == seed
                        ),
                    )
                    for seed in SEEDS
                },
                "by_mean": sorted(
                    ORDERS,
                    key=lambda order: payload["aggregate"][metric][order]["mean"],
                ),
            }
            for metric in ("valid_ppl", "test_ppl")
        }
        payload["measured_training_seconds"] = sum(
            row["train_seconds"] for rows in runs.values() for row in rows
        )
        payload["measured_evaluation_seconds"] = sum(
            row["eval_seconds"] for rows in runs.values() for row in rows
        )
    payload["complete"] = True
    persist(args.output, payload)
    print(f"Complete: {args.output} and {args.output.with_suffix('.csv')}", flush=True)


if __name__ == "__main__":
    main()
