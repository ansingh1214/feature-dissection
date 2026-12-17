#!/usr/bin/env python3
"""Token shards -> raw top-k activations (the feature side of the store).

Runs the base model on token shards, captures the residual stream after
block --gs-layer (== HF hidden_states[--gs-layer + 1]), applies the
GemmaScope JumpReLU encoder (pre = x @ W_enc + b_enc;
acts = (pre > threshold) * relu(pre); no b_dec), and writes raw top --nnz
activations per token to <act-root>/.../temp_raw/, plus a manifest carrying
n_features off W_enc's shape. GPU, one process per GPU, sharded by
--shard-ids. compute_stats.py and build_index.py turn temp_raw into the index.

--width and --l0 are only path components of the GemmaScope repo layout;
every count comes from the loaded arrays.

Usage:
  python scripts/text/encode.py --shard-ids 0 1 2 3 --gpu 0 \\
      --shards-dir <toks> --act-root <acts>
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel

from feature_dissection.provenance import log_provenance

sys.stdout.reconfigure(line_buffering=True)


class StopForward(Exception):
    pass


def parse_args():
    p = argparse.ArgumentParser(description="token shards -> raw activations")
    p.add_argument("--shard-ids", type=int, nargs="+", required=True)
    p.add_argument("--model", default="unsloth/gemma-2-2b",
                   help="base model repo (google/gemma-2-2b is gated)")
    p.add_argument("--model-id", default="google/gemma-2-2b",
                   help="the model's Hugging Face id, recorded in the manifest")
    p.add_argument("--sae-repo", default="google/gemma-scope-2b-pt-res")
    p.add_argument("--gs-layer", type=int, default=19,
                   help="0-based block index; residual read after this block")
    p.add_argument("--width", default="65k")
    p.add_argument("--l0", type=int, default=63)
    p.add_argument("--nnz", type=int, default=256, help="raw slots per token")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--encode-chunk", type=int, default=8192,
                   help="tokens per SAE-encode chunk (memory cap)")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--shards-dir", required=True)
    p.add_argument("--act-root", required=True)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def sae_path(args):
    return (f"layer_{args.gs_layer}/width_{args.width}/"
            f"average_l0_{args.l0}/params.npz")


def load_sae_encoder(args, device):
    """Encoder params only; feature count comes from W_enc's shape."""
    p = hf_hub_download(args.sae_repo, sae_path(args))
    d = np.load(p)
    return (torch.from_numpy(d["W_enc"]).to(device, torch.float32),
            torch.from_numpy(d["b_enc"]).to(device, torch.float32),
            torch.from_numpy(d["threshold"]).to(device, torch.float32))


@torch.no_grad()
def encode_shard(tokens, boundaries, model, hook_layer, W_enc, b_enc,
                 threshold, device, nnz, batch_size, chunk, pad_id):
    """Per-token raw top-k arrays aligned with token rows. Docs are batched
    longest-first to minimize padding; rows land in original shard order."""
    n_tok = len(tokens)
    n_feat = W_enc.shape[1]
    doc_tok = [tokens[s:e] for s, e in boundaries]
    lengths = np.array([len(t) for t in doc_tok])
    order = np.argsort(-lengths)

    out_idx = np.empty((n_tok, nnz), dtype=np.int32)
    out_val = np.empty((n_tok, nnz), dtype=np.float16)
    out_next = np.empty(n_tok, dtype=np.float16)
    out_l0 = np.empty(n_tok, dtype=np.int16)
    captured = {}

    def hook(_m, _inp, output):
        captured["h"] = output[0] if isinstance(output, tuple) else output
        raise StopForward

    handle = hook_layer.register_forward_hook(hook)
    lossy = 0
    try:
        for bi in range(0, len(boundaries), batch_size):
            batch_docs = order[bi:bi + batch_size]
            blens = lengths[batch_docs]
            maxlen = int(blens.max())
            ids = np.full((len(batch_docs), maxlen), pad_id, dtype=np.int64)
            attn = np.zeros((len(batch_docs), maxlen), dtype=np.int64)
            for j, di in enumerate(batch_docs):
                ids[j, :blens[j]] = doc_tok[di]
                attn[j, :blens[j]] = 1
            try:
                model(input_ids=torch.from_numpy(ids).to(device),
                      attention_mask=torch.from_numpy(attn).to(device))
            except StopForward:
                pass
            h = captured.pop("h")
            for j, di in enumerate(batch_docs):
                L = int(blens[j])
                x = h[j, :L].float()
                s, _ = boundaries[di]
                for c0 in range(0, L, chunk):
                    c1 = min(c0 + chunk, L)
                    pre = x[c0:c1] @ W_enc + b_enc
                    acts = torch.where(pre > threshold, torch.relu(pre),
                                       torch.zeros_like(pre))
                    l0 = (acts > 0).sum(-1).to(torch.int16)
                    topv, topi = torch.topk(acts, min(nnz + 1, n_feat), dim=-1)
                    nxt = (topv[:, nnz] if topv.shape[1] > nnz
                           else torch.zeros(c1 - c0, device=device))
                    rs, re = s + c0, s + c1
                    out_idx[rs:re] = topi[:, :nnz].to(torch.int32).cpu().numpy()
                    out_val[rs:re] = topv[:, :nnz].to(torch.float16).cpu().numpy()
                    out_next[rs:re] = nxt.to(torch.float16).cpu().numpy()
                    out_l0[rs:re] = l0.cpu().numpy()
                    lossy += int((nxt > 0).sum())
    finally:
        handle.remove()
    return out_idx, out_val, out_next, out_l0, lossy


def main():
    start = datetime.now(timezone.utc)
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    out_dir = (Path(args.act_root) / f"layer_{args.gs_layer}" /
               f"width_{args.width}" / f"l0_{args.l0}" / "temp_raw")
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = Path(args.shards_dir)

    run_ids = [s for s in args.shard_ids
               if args.force or not (out_dir / f"shard_{s:04d}.npz").exists()]
    skipped = sorted(set(args.shard_ids) - set(run_ids))
    if skipped:
        print(f"[SKIP] {len(skipped)} shards exist: {skipped}")
    if not run_ids:
        print("Nothing to do.")
        return

    print(f"GPU {args.gpu}: loading {args.model} (AutoModel, no LM head)...")
    model = AutoModel.from_pretrained(
        args.model, dtype=torch.bfloat16,
        attn_implementation="eager").to(device).eval()
    hook_layer = model.layers[args.gs_layer]
    pad_id = model.config.pad_token_id or 0
    W_enc, b_enc, threshold = load_sae_encoder(args, device)
    print(f"  W_enc{tuple(W_enc.shape)}  nnz={args.nnz}")
    (out_dir / "manifest.json").write_text(json.dumps(dict(
        n_features=int(W_enc.shape[1]), model=args.model_id,
        model_source=args.model,
        sae_repo=args.sae_repo, sae_path=sae_path(args),
        nnz_raw=args.nnz), indent=2))

    t_start = time.time()
    total_tok = total_lossy = 0
    for sid in run_ids:
        d = np.load(shards_dir / f"shard_{sid:04d}.npz")
        t0 = time.time()
        idx, val, nxt, l0, lossy = encode_shard(
            d["tokens"], d["boundaries"], model, hook_layer, W_enc, b_enc,
            threshold, device, args.nnz, args.batch_size, args.encode_chunk,
            pad_id)
        np.savez(out_dir / f"shard_{sid:04d}.npz",
                 topk_idx=idx, topk_val=val, next_val=nxt, n_nonzero=l0,
                 boundaries=d["boundaries"], doc_ids=d["doc_ids"])
        n_tok = len(d["tokens"])
        total_tok += n_tok
        total_lossy += lossy
        dt = time.time() - t0
        print(f"  shard {sid:04d}: {n_tok:,} tok, meanL0={l0.mean():.1f}, "
              f"lossy={lossy}, {dt:.1f}s ({n_tok/dt:.0f} tok/s)")
        torch.cuda.empty_cache()

    elapsed = time.time() - t_start
    print(f"\n  GPU {args.gpu}: {len(run_ids)} shards, {total_tok:,} tokens, "
          f"lossy={total_lossy}, wall {elapsed:.0f}s")
    log_provenance(
        script_name="encode_text", args=args,
        inputs={"shards_dir": args.shards_dir, "sae": sae_path(args),
                "model": args.model},
        outputs={"output_dir": str(out_dir)},
        summary=(f"GPU {args.gpu}: {len(run_ids)} shards, {total_tok:,} "
                 f"tokens, lossy={total_lossy}, {elapsed:.0f}s"),
        extra={"total_tokens": total_tok, "total_lossy": total_lossy,
               "hidden_states_index": args.gs_layer + 1},
        start_time=start)


if __name__ == "__main__":
    main()
