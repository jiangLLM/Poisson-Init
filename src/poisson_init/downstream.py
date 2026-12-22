"""Zero-conversion downstream evaluation on saved BF16 weight snapshots via `lm-evaluation-harness`.

Directly wraps a native `Poisson-Init` `.pt` snapshot (no HuggingFace checkpoint conversion needed)
and supports 8-GPU data-parallel evaluation under `torchrun` as well as shallow routed-expert
prefix lesions (`--mask-routed-prefixes 0,3,6`):

    # Single-GPU evaluation:
    python -m poisson_init.downstream runs/poisson-s0/weights/step_0090000.pt --out runs/poisson-s0/downstream_90k.json

    # Fast 8-GPU data-parallel evaluation (~2 min on 8 x H100):
    torchrun --standalone --nproc_per_node 8 -m poisson_init.downstream \
        runs/poisson-s0/weights/step_0090000.pt \
        --mask-routed-prefixes 0,3,6 \
        --out runs/poisson-s0/downstream_90k.json
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .analyze import load_snapshot, parse_snapshot_step
from .config import PRESETS
from .evaluate import routed_masked
from .hf_sync import HFSyncer
from .prepare_data import EOT

# Standard continuous-signal & commonsense/reading zero-shot suite for 5B (0.244B-active) FineWeb-Edu models.
DEFAULT_TASKS = "hellaswag,piqa,arc_easy,arc_challenge,winogrande,openbookqa,sciq,lambada_openai"


def encode_context_continuation(
    encode_fn,
    context: str,
    continuation: str,
    eot_token: int = EOT,
) -> tuple[list[int], list[int]]:
    """Encode `(context, continuation)` transferring trailing context spaces onto `continuation`
    so GPT-2 BPE leading-space tokens tokenize cleanly at the boundary."""
    if not context:
        return [eot_token], list(encode_fn(continuation))
    n_spaces = len(context) - len(context.rstrip(" "))
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    ctx_ids = [eot_token] if not context else list(encode_fn(context))
    cont_ids = list(encode_fn(continuation))
    return ctx_ids, cont_ids


@torch.no_grad()
def score_token_pairs(
    model,
    pairs: list[tuple[list[int], list[int]]],
    device: torch.device,
    *,
    batch_size: int = 16,
    max_seq_len: int | None = None,
) -> list[tuple[float, bool]]:
    """Compute `(sum_logprob, is_greedy)` for a list of `(context_ids, continuation_ids)` pairs."""
    if not pairs:
        return []
    max_len = model.cfg.max_seq_len if max_seq_len is None else min(max_seq_len, model.cfg.max_seq_len)

    # Sort by length to minimize padding waste inside each micro-batch, then restore original order.
    indexed: list[tuple[int, list[int], list[int]]] = []
    for idx, (ctx, cont) in enumerate(pairs):
        if not cont:
            indexed.append((idx, [], []))
            continue
        if len(cont) > max_len:
            cont = cont[-max_len:]
            ctx = [EOT]
        full = (ctx + cont)[-(max_len + 1) :]
        if len(full) <= len(cont):
            full = [EOT, *cont][-max_len - 1 :]
        inp = full[:-1]
        indexed.append((idx, inp, cont[-len(inp) :]))

    order = sorted(range(len(indexed)), key=lambda i: len(indexed[i][1]), reverse=True)
    results: list[tuple[float, bool]] = [(0.0, True)] * len(pairs)

    for start in range(0, len(order), batch_size):
        chunk_idx = order[start : start + batch_size]
        non_empty = [i for i in chunk_idx if indexed[i][1]]
        if not non_empty:
            continue
        t_max = max(len(indexed[i][1]) for i in non_empty)
        tokens = torch.full((len(non_empty), t_max), EOT, dtype=torch.long, device=device)
        for row, i in enumerate(non_empty):
            inp = indexed[i][1]
            tokens[row, : len(inp)] = torch.tensor(inp, dtype=torch.long, device=device)
        logits = model(tokens)
        for row, i in enumerate(non_empty):
            orig_idx, inp, cont = indexed[i]
            k = len(cont)
            L = len(inp)
            slice_logits = logits[row, L - k : L].float()
            log_probs = F.log_softmax(slice_logits, dim=-1)
            tgt = torch.tensor(cont, dtype=torch.long, device=device)
            token_ll = log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum().item()
            greedy = bool((slice_logits.argmax(dim=-1) == tgt).all().item())
            results[orig_idx] = (float(token_ll), greedy)
    return results


@torch.no_grad()
def score_rolling_sequences(
    model,
    sequences: list[list[int]],
    device: torch.device,
    *,
    batch_size: int = 16,
    max_seq_len: int | None = None,
) -> list[float]:
    """Compute exact sliding-window log-likelihood sums over arbitrary-length token lists."""
    max_len = model.cfg.max_seq_len if max_seq_len is None else min(max_seq_len, model.cfg.max_seq_len)
    windows: list[tuple[int, list[int], list[int]]] = []
    for doc_idx, seq in enumerate(sequences):
        if not seq:
            continue
        # First window starts from EOT predicting `seq[:max_len]`, subsequent windows stride by `max_len`.
        pos = 0
        while pos < len(seq):
            end = min(len(seq), pos + max_len)
            pred = seq[pos:end]
            ctx_start = max(0, end - max_len - 1)
            prefix = [EOT, *seq[: end - 1]] if pos == 0 else seq[ctx_start : end - 1]
            inp = prefix[-max_len:]
            windows.append((doc_idx, inp, pred))
            pos = end

    totals = [0.0] * len(sequences)
    pairs = [(inp, pred) for _, inp, pred in windows]
    scored = score_token_pairs(model, pairs, device, batch_size=batch_size, max_seq_len=max_len)
    for (doc_idx, _, _), (ll, _) in zip(windows, scored):
        totals[doc_idx] += ll
    return totals


@torch.no_grad()
def greedy_generate_until(
    model,
    encode_fn,
    decode_fn,
    prompts: list[tuple[str, list[str], int]],
    device: torch.device,
) -> list[str]:
    """Autoregressively decode greedy continuations up to `max_gen_toks` or any stop sequence."""
    max_len = model.cfg.max_seq_len
    outputs: list[str] = []
    for context, stop_seqs, max_gen_toks in prompts:
        ids = list(encode_fn(context)) if context else [EOT]
        generated: list[int] = []
        for _ in range(max(1, max_gen_toks)):
            window = ids[-max_len:]
            inp = torch.tensor([window], dtype=torch.long, device=device)
            next_tok = int(model(inp)[0, -1].argmax(dim=-1).item())
            if next_tok == EOT:
                break
            generated.append(next_tok)
            ids.append(next_tok)
            text = decode_fn(generated)
            if any(s and s in text for s in stop_seqs):
                break
        text = decode_fn(generated)
        for s in stop_seqs:
            if s and s in text:
                text = text.split(s, 1)[0]
        outputs.append(text)
    return outputs


def _extract_summary_metrics(raw_results: dict) -> dict[str, dict[str, float]]:
    """Extract primary accuracy / normalized-accuracy metrics per benchmark from `lm-eval` output."""
    table: dict[str, dict[str, float]] = {}
    for task, vals in sorted((raw_results or {}).get("results", {}).items()):
        if not isinstance(vals, dict):
            continue
        preferred = None
        for key in ("acc_norm,none", "acc,none", "exact_match,none", "acc_norm", "acc", "perplexity,none"):
            if key in vals and isinstance(vals[key], (int, float)):
                preferred = (key.split(",")[0], float(vals[key]))
                break
        entry: dict[str, float] = {}
        for k, v in vals.items():
            if isinstance(v, (int, float)):
                entry[k] = round(float(v), 6)
        if preferred is not None:
            entry["primary_metric_value"] = round(preferred[1], 6)
        table[task] = entry
    return table


def build_lm_eval_wrapper(model, device: torch.device, *, batch_size: int = 16, rank: int = 0, world_size: int = 1):
    """Wrap a loaded `Transformer` as an `lm_eval.api.model.LM` instance."""
    import tiktoken
    from lm_eval.api.model import LM

    enc = tiktoken.get_encoding("gpt2")

    class PoissonInitEvalLM(LM):
        def __init__(self) -> None:
            super().__init__()
            self._rank = rank
            self._world_size = world_size

        @property
        def eot_token_id(self) -> int:
            return EOT

        @property
        def max_length(self) -> int:
            return model.cfg.max_seq_len

        @property
        def max_gen_toks(self) -> int:
            return 256

        @property
        def batch_size(self) -> int:
            return batch_size

        @property
        def device(self) -> torch.device:
            return device

        @property
        def rank(self) -> int:
            return self._rank

        @property
        def world_size(self) -> int:
            return self._world_size

        @property
        def tokenizer_name(self) -> str:
            return "gpt2"

        def all_gather(self, tensor: torch.Tensor) -> torch.Tensor:
            t = tensor.unsqueeze(0) if tensor.ndim == 0 else tensor
            if self._world_size <= 1 or not dist.is_initialized():
                return t
            comm_t = t.to(device) if device.type == "cuda" else t.cpu()
            chunks = [torch.empty_like(comm_t) for _ in range(self._world_size)]
            dist.all_gather(chunks, comm_t)
            return torch.cat(chunks, dim=0).to(tensor.device)

        def gather_object(self, obj, dst: int = 0):
            if self._world_size <= 1 or not dist.is_initialized():
                return [obj]
            gathered = [None] * self._world_size if self._rank == dst else None
            dist.gather_object(obj, gathered, dst=dst)
            return gathered

        def barrier(self) -> None:
            if self._world_size > 1 and dist.is_initialized():
                dist.barrier()

        def tok_encode(self, string: str) -> list[int]:
            return list(enc.encode_ordinary(string))

        def tok_decode(self, tokens: list[int]) -> str:
            return enc.decode(tokens)

        def loglikelihood(self, requests) -> list[tuple[float, bool]]:
            pairs = []
            for req in requests:
                ctx, cont = req.args if hasattr(req, "args") else req
                pairs.append(encode_context_continuation(enc.encode_ordinary, ctx, cont, EOT))
            return score_token_pairs(model, pairs, device, batch_size=batch_size)

        def loglikelihood_rolling(self, requests) -> list[float]:
            seqs = []
            for req in requests:
                (text,) = req.args if hasattr(req, "args") else req
                seqs.append(list(enc.encode_ordinary(text)))
            return score_rolling_sequences(model, seqs, device, batch_size=batch_size)

        def generate_until(self, requests) -> list[str]:
            prompts = []
            for req in requests:
                ctx, gen_kwargs = req.args if hasattr(req, "args") else req
                kw = dict(gen_kwargs or {})
                until = kw.get("until", [])
                if isinstance(until, str):
                    until = [until]
                max_toks = int(kw.get("max_gen_toks", self.max_gen_toks))
                prompts.append((ctx, list(until), max_toks))
            return greedy_generate_until(model, enc.encode_ordinary, enc.decode, prompts, device)

    return PoissonInitEvalLM()


def evaluate_snapshot(
    weights_path: Path,
    *,
    model_name: str = "5b",
    tasks: list[str] | None = None,
    num_fewshot: int | None = None,
    batch_size: int = 16,
    limit: float | None = None,
    mask_prefixes: list[int] | None = None,
) -> dict | None:
    """Run `lm-eval` across `tasks` (and optional shallow routed-expert prefix masks).
    Returns the aggregated JSON summary on rank 0 (`None` on non-zero distributed ranks)."""
    import lm_eval

    distributed = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank) if cuda else torch.device("cpu")
    if distributed and not dist.is_initialized():
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=60))
    rank = dist.get_rank() if (distributed and dist.is_initialized()) else 0
    world = dist.get_world_size() if (distributed and dist.is_initialized()) else 1

    task_list = tasks or [t.strip() for t in DEFAULT_TASKS.split(",") if t.strip()]
    prefixes = mask_prefixes if mask_prefixes is not None else [0]
    try:
        model = load_snapshot(weights_path, model_name, device)
        lm = build_lm_eval_wrapper(model, device, batch_size=batch_size, rank=rank, world_size=world)
        moe_ids = [b.layer_id for b in model.moe_blocks]

        cohorts: dict[str, dict] = {}
        for k_prefix in prefixes:
            if distributed:
                dist.barrier()
            t0 = time.time()
            masked_ids = moe_ids[:k_prefix] if k_prefix > 0 else []
            label = "intact" if k_prefix <= 0 else f"mask_L{moe_ids[0]}_{moe_ids[min(k_prefix, len(moe_ids)) - 1]}"
            with routed_masked(model, masked_ids):
                raw = lm_eval.simple_evaluate(
                    model=lm,
                    tasks=task_list,
                    num_fewshot=num_fewshot,
                    batch_size=batch_size,
                    limit=limit,
                    log_samples=False,
                )
            if rank == 0 and raw is not None:
                summary = _extract_summary_metrics(raw)
                primaries = [v["primary_metric_value"] for v in summary.values() if "primary_metric_value" in v]
                mean_acc = round(sum(primaries) / len(primaries), 6) if primaries else None
                cohorts[label] = {
                    "masked_moe_layers": masked_ids,
                    "mean_primary": mean_acc,
                    "elapsed_s": round(time.time() - t0, 1),
                    "tasks": summary,
                }
                print(
                    f"[Downstream] {weights_path.name} ({label}): "
                    f"mean={100 * mean_acc:.2f}% across {len(primaries)} tasks in {time.time() - t0:.1f}s"
                    if mean_acc is not None
                    else f"[Downstream] {weights_path.name} ({label}) finished in {time.time() - t0:.1f}s",
                    flush=True,
                )

        if rank != 0:
            return None
        return {
            "weights": str(weights_path),
            "step": parse_snapshot_step(weights_path),
            "model": model_name,
            "tasks": task_list,
            "num_fewshot": num_fewshot,
            "world_size": world,
            "cohorts": cohorts,
        }
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("weights", type=Path, help="Path to BF16 snapshot (e.g. runs/poisson-s0/weights/step_0090000.pt)")
    p.add_argument("--out", type=Path, required=True, help="Output JSON path for downstream benchmark results")
    p.add_argument("--model", default="5b", choices=sorted(PRESETS))
    p.add_argument("--tasks", default=DEFAULT_TASKS, help=f"Comma-separated lm-eval tasks (default: {DEFAULT_TASKS})")
    p.add_argument("--num-fewshot", type=int, default=None, help="Override default few-shot count (default: 0-shot)")
    p.add_argument("--batch-size", type=int, default=16, help="Per-GPU evaluation micro-batch size (default: 16)")
    p.add_argument("--limit", type=float, default=None, help="Optional per-task item cap/fraction for smoke checks")
    p.add_argument(
        "--mask-routed-prefixes",
        default="0,3,6",
        help="Comma-separated early MoE prefix counts to zero-mask (0 = intact model; default: 0,3,6)",
    )
    p.add_argument("--hf-sync-repo", default="", help="Optional HuggingFace repo to upload the output JSON to")
    p.add_argument("--hf-sync-prefix", default="resume90k")
    p.add_argument("--hf-sync-branch", default="auto")
    p.add_argument("--hf-repo-type", default="dataset", choices=("dataset", "model"))
    p.add_argument("--run-id", default="", help="Run ID for HuggingFace upload path (inferred from weights path)")
    args = p.parse_args(argv)

    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]
    prefixes = [int(x.strip()) for x in args.mask_routed_prefixes.split(",") if x.strip()]
    result = evaluate_snapshot(
        args.weights,
        model_name=args.model,
        tasks=task_list,
        num_fewshot=args.num_fewshot,
        batch_size=args.batch_size,
        limit=args.limit,
        mask_prefixes=prefixes,
    )
    if result is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        os.replace(tmp, args.out)
        if args.hf_sync_repo:
            run_id = args.run_id or args.weights.parent.parent.name
            syncer = HFSyncer(
                args.hf_sync_repo,
                run_id,
                prefix=args.hf_sync_prefix,
                branch=args.hf_sync_branch,
                repo_type=args.hf_repo_type,
            )
            syncer.sync_file(
                args.out,
                args.out.name,
                f"[{run_id}] downstream evaluation {args.out.name}",
                blocking=True,
            )


if __name__ == "__main__":
    main()
