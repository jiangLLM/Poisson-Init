"""Tokenize FineWeb-Edu with the GPT-2 tokenizer into uint16 shards, or generate synthetic shards.

    python -m poisson_init.prepare_data --out data/fineweb_edu --train-tokens 25e9
    python -m poisson_init.prepare_data --out data/synthetic --synthetic 2e6 --val-tokens 5e5

Parquet files of the FineWeb-Edu subset are downloaded and tokenized in parallel waves of `--workers` files;
each document is prefixed with `<|endoftext|>` (`50256`). Train shards are written in sorted parquet order
until `--train-tokens` is reached, and the held-out validation shard is taken from the subset's last parquet
file truncated to `--val-tokens`. Rerunning resumes from shards already written.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

EOT = 50256
WRITE_CHUNK = 1 << 24

_encoder = None


def _encode_batch(texts: list[str]) -> list[list[int]]:
    global _encoder
    if _encoder is None:
        import tiktoken

        _encoder = tiktoken.get_encoding("gpt2")
    return _encoder.encode_ordinary_batch(texts, num_threads=1)


def tokenize_file(repo: str, name: str, out: Path, cache: Path, limit: int | None) -> int:
    """Download one parquet file, write its GPT-2 uint16 tokens to `out`, and remove the cached parquet."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    local = hf_hub_download(repo, name, repo_type="dataset", cache_dir=str(cache / "hub"))
    tmp = out.with_suffix(".tmp")
    written = 0
    buffer: list[np.ndarray] = []
    buffered = 0
    with open(tmp, "wb") as f:

        def flush() -> None:
            nonlocal written, buffer, buffered
            chunk = np.concatenate(buffer)
            if limit is not None:
                chunk = chunk[: limit - written]
            chunk.tofile(f)
            written += len(chunk)
            buffer, buffered = [], 0

        for batch in pq.ParquetFile(local).iter_batches(columns=["text"], batch_size=1024):
            for ids in _encode_batch(batch.column(0).to_pylist()):
                buffer.append(np.asarray([EOT, *ids], dtype=np.uint16))
                buffered += len(ids) + 1
            if buffered >= WRITE_CHUNK or (limit is not None and written + buffered >= limit):
                flush()
                if limit is not None and written >= limit:
                    break
        if buffer:
            flush()
    os.replace(tmp, out)
    real_local = Path(os.path.realpath(local))
    Path(local).unlink(missing_ok=True)
    real_local.unlink(missing_ok=True)
    return written


def list_files(repo: str, subset: str) -> list[str]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(repo, repo_type="dataset")
    return sorted(f for f in files if f.startswith(subset.rstrip("/") + "/") and f.endswith(".parquet"))


def prepare(out: Path, repo: str, subset: str, train_tokens: int, val_tokens: int, workers: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "_cache"
    progress_path = out / "progress.json"
    done = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    files = list_files(repo, subset)
    if len(files) < 2:
        raise RuntimeError(f"found {len(files)} parquet files under {repo}/{subset}")
    val_file, train_files = files[-1], files[:-1]

    def shard_name(i: int) -> str:
        return f"train_{i:05d}.bin"

    began = time.time()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        if "val_000.bin" not in done:
            done["val_000.bin"] = pool.submit(
                tokenize_file, repo, val_file, out / "val_000.bin", cache, val_tokens
            ).result()
            progress_path.write_text(json.dumps(done))
        total = sum(n for name, n in done.items() if name.startswith("train_"))
        i = 0
        while total < train_tokens and i < len(train_files):
            wave = []
            while len(wave) < workers and i < len(train_files):
                if shard_name(i) not in done:
                    wave.append((i, pool.submit(tokenize_file, repo, train_files[i], out / shard_name(i), cache, None)))
                i += 1
            for j, future in wave:
                done[shard_name(j)] = future.result()
                progress_path.write_text(json.dumps(done))
            total = sum(n for name, n in done.items() if name.startswith("train_"))
            print(
                f"{total / 1e9:.2f}B train tokens in {sum(k.startswith('train_') for k in done)} shards after "
                f"{(time.time() - began) / 60:.0f} min",
                flush=True,
            )

    train, count = [], 0
    for name in sorted(k for k in done if k.startswith("train_")):
        if count >= train_tokens:
            (out / name).unlink(missing_ok=True)
            del done[name]
            continue
        train.append(name)
        count += done[name]
    progress_path.write_text(json.dumps(done))
    meta = {
        "tokenizer": "gpt2",
        "eot": EOT,
        "dtype": "uint16",
        "source": f"{repo}/{subset}",
        "train": train,
        "train_tokens": count,
        "val": ["val_000.bin"],
        "val_tokens": done["val_000.bin"],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    shutil.rmtree(cache, ignore_errors=True)
    return meta


def synthetic(out: Path, train_tokens: int, val_tokens: int, seed: int = 0) -> dict:
    """Write deterministic synthetic uint16 shards with `<|endoftext|>` roughly every 1,000 tokens."""
    if train_tokens < 1 or val_tokens < 1:
        raise ValueError(f"train_tokens ({train_tokens}) and val_tokens ({val_tokens}) must both be >= 1")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for name, n in (("train_00000.bin", train_tokens), ("val_000.bin", val_tokens)):
        tokens = rng.integers(0, EOT, size=n, dtype=np.uint16)
        tokens[rng.random(n) < 1e-3] = EOT
        tokens.tofile(out / name)
    meta = {
        "tokenizer": "gpt2",
        "eot": EOT,
        "dtype": "uint16",
        "source": "synthetic",
        "train": ["train_00000.bin"],
        "train_tokens": train_tokens,
        "val": ["val_000.bin"],
        "val_tokens": val_tokens,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True, help="Output shard directory")
    p.add_argument("--repo", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--subset", default="sample/100BT")
    p.add_argument("--train-tokens", type=float, default=25e9)
    p.add_argument("--val-tokens", type=float, default=2e7)
    p.add_argument("--workers", type=int, default=max(1, min(32, (os.cpu_count() or 2) // 2)))
    p.add_argument("--synthetic", type=float, default=0.0, help="Write this many synthetic train tokens offline")
    p.add_argument("--seed", type=int, default=0, help="RNG seed for --synthetic mode")
    args = p.parse_args(argv)
    if int(args.val_tokens) < 1 or (not args.synthetic and int(args.train_tokens) < 1):
        p.error("--train-tokens and --val-tokens must be >= 1")
    if args.synthetic:
        if int(args.synthetic) < 1:
            p.error("--synthetic must be >= 1 when enabled")
        meta = synthetic(args.out, int(args.synthetic), int(args.val_tokens), seed=args.seed)
    else:
        meta = prepare(args.out, args.repo, args.subset, int(args.train_tokens), int(args.val_tokens), args.workers)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("train",)}), flush=True)


if __name__ == "__main__":
    main()
