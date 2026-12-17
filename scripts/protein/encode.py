#!/usr/bin/env python3
"""Token shards -> raw top-k activations per residue.

Reads each protein's sequence from the token shard, runs ESM-2, reads the
residual stream at hidden state --esm-layer, and applies the InterPLM encoder
(acts = relu((x - b_dec) @ W_enc.T + b_enc)). Writes the top --nnz
activations per residue to <act-root>/layer_N/temp_raw/, and a manifest
recording n_features from W_enc's shape.

ESM-2 adds <cls> and <eos> tokens; the script keeps only residue rows. 

next_val is the largest activation outside the top k. n_nonzero is the
pre-truncation nonzero count.

GPU, one process per GPU, sharded by --shard-ids.

Usage:
  python scripts/protein/encode.py --shard-ids 0 1 2 3 --gpu 0 \\
      --esm-dir <esm2> --model-id facebook/esm2_t33_650M_UR50D \\
      --sae-path <ae.pt> --sae-repo Elana/InterPLM-esm2-650m \\
      --sae-file layer_33/ae_unnormalized.pt \\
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
from transformers import AutoTokenizer, EsmModel

from feature_dissection.provenance import log_provenance
from feature_dissection.store import read_alphabet

sys.stdout.reconfigure(line_buffering=True)


def parse_args():
    p = argparse.ArgumentParser(description="token shards -> raw activations")
    p.add_argument("--shard-ids", type=int, nargs="+", required=True)
    p.add_argument("--esm-dir", required=True,
                   help="local ESM-2 checkpoint directory")
    p.add_argument("--model-id", required=True,
                   help="the checkpoint's Hugging Face id, recorded in the manifest")
    p.add_argument("--sae-path", required=True, help="local InterPLM ae.pt")
    p.add_argument("--sae-repo", required=True,
                   help="the SAE's Hugging Face repo id, recorded in the manifest")
    p.add_argument("--sae-file", required=True,
                   help="the SAE file's path inside that repo")
    p.add_argument("--esm-layer", type=int, default=33,
                   help="which hidden state to read from the model")
    p.add_argument("--nnz", type=int, default=256, help="raw slots per residue")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--encode-chunk", type=int, default=8192,
                   help="residues per SAE-encode chunk")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--shards-dir", required=True)
    p.add_argument("--act-root", required=True)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def load_sae(path, device):
    """InterPLM encoder weights: (W_enc, b_enc, b_dec)."""
    sae = torch.load(path, map_location="cpu", weights_only=True)
    return (sae["encoder.weight"].to(device, torch.float32),
            sae["encoder.bias"].to(device, torch.float32),
            sae["bias"].to(device, torch.float32))


def sequences_of(shard, id_to_letter):
    """Residue strings for each protein in the shard."""
    tokens, bounds = shard["tokens"], shard["boundaries"]
    return ["".join(id_to_letter[i] for i in tokens[s:e]) for s, e in bounds]


@torch.no_grad()
def encode_shard(sequences, boundaries, tok, esm, layer, W_enc, b_enc, b_dec,
                 device, nnz, batch_size, chunk):
    """Per-residue raw top-k arrays aligned with the shard's token rows.

    Proteins are batched longest-first to limit padding. The function writes
    rows at each protein's offset, preserving shard order.

    Raises:
        ValueError: Scored token count does not match sequence length.
    """
    n_res = int(boundaries[-1, 1])
    n_feat = W_enc.shape[0]
    lengths = np.array([len(s) for s in sequences])
    order = np.argsort(-lengths)

    out_idx = np.empty((n_res, nnz), dtype=np.int32)
    out_val = np.empty((n_res, nnz), dtype=np.float16)
    out_next = np.empty(n_res, dtype=np.float16)
    out_l0 = np.empty(n_res, dtype=np.int16)
    lossy = 0

    for bi in range(0, len(sequences), batch_size):
        batch = order[bi:bi + batch_size]
        inputs = tok([sequences[i] for i in batch], return_tensors="pt",
                     padding=True, truncation=False)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        hidden = esm(**inputs, output_hidden_states=True).hidden_states[layer]
        scored = inputs["attention_mask"].sum(dim=1) - 2   # drop <cls>, <eos>
        for j, di in enumerate(batch):
            length = int(lengths[di])
            if int(scored[j]) != length:
                raise ValueError(
                    f"protein {di}: got {int(scored[j])} scored tokens, "
                    f"expected {length}")
            x = hidden[j, 1:length + 1].float()
            start = int(boundaries[di, 0])
            for c0 in range(0, length, chunk):
                c1 = min(c0 + chunk, length)
                acts = torch.relu((x[c0:c1] - b_dec) @ W_enc.T + b_enc)
                topv, topi = torch.topk(acts, min(nnz + 1, n_feat), dim=-1)
                nxt = (topv[:, nnz] if topv.shape[1] > nnz
                       else torch.zeros(c1 - c0, device=device))
                rs, re = start + c0, start + c1
                out_idx[rs:re] = topi[:, :nnz].to(torch.int32).cpu().numpy()
                out_val[rs:re] = topv[:, :nnz].to(torch.float16).cpu().numpy()
                out_next[rs:re] = nxt.to(torch.float16).cpu().numpy()
                out_l0[rs:re] = (acts > 0).sum(-1).to(torch.int16).cpu().numpy()
                lossy += int((nxt > 0).sum())
        del hidden, inputs
    return out_idx, out_val, out_next, out_l0, lossy


def main():
    start = datetime.now(timezone.utc)
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    shards_dir = Path(args.shards_dir)
    out_dir = Path(args.act_root) / f"layer_{args.esm_layer}" / "temp_raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    run_ids = [s for s in args.shard_ids
               if args.force or not (out_dir / f"shard_{s:04d}.npz").exists()]
    skipped = sorted(set(args.shard_ids) - set(run_ids))
    if skipped:
        print(f"[SKIP] {len(skipped)} shards exist: {skipped}")
    if not run_ids:
        print("Nothing to do.")
        return

    symbols = read_alphabet(shards_dir)["symbols"]
    id_to_letter = [symbols[str(i)] for i in range(len(symbols))]

    print(f"GPU {args.gpu}: loading {args.esm_dir}...")
    tok = AutoTokenizer.from_pretrained(args.esm_dir)
    esm = EsmModel.from_pretrained(args.esm_dir, add_pooling_layer=False)
    esm = esm.to(device).eval()
    W_enc, b_enc, b_dec = load_sae(args.sae_path, device)
    print(f"  W_enc{tuple(W_enc.shape)}  alphabet {len(id_to_letter)}  "
          f"nnz={args.nnz}")
    (out_dir / "manifest.json").write_text(json.dumps(dict(
        n_features=int(W_enc.shape[0]), model=args.model_id,
        sae_repo=args.sae_repo, sae_path=args.sae_file,
        esm_layer=args.esm_layer, nnz_raw=args.nnz), indent=2))

    t_start = time.time()
    total_res = total_lossy = 0
    for sid in run_ids:
        d = np.load(shards_dir / f"shard_{sid:04d}.npz")
        t0 = time.time()
        idx, val, nxt, l0, lossy = encode_shard(
            sequences_of(d, id_to_letter), d["boundaries"], tok, esm,
            args.esm_layer, W_enc, b_enc, b_dec, device, args.nnz,
            args.batch_size, args.encode_chunk)
        np.savez(out_dir / f"shard_{sid:04d}.npz",
                 topk_idx=idx, topk_val=val, next_val=nxt, n_nonzero=l0,
                 boundaries=d["boundaries"], doc_ids=d["doc_ids"])
        n_res = idx.shape[0]
        total_res += n_res
        total_lossy += lossy
        dt = time.time() - t0
        print(f"  shard {sid:04d}: {n_res:,} residues, meanL0={l0.mean():.1f}, "
              f"lossy={lossy}, {dt:.1f}s ({n_res/dt:.0f} res/s)")
        torch.cuda.empty_cache()

    elapsed = time.time() - t_start
    print(f"\n  GPU {args.gpu}: {len(run_ids)} shards, {total_res:,} residues, "
          f"lossy={total_lossy}, wall {elapsed:.0f}s")
    log_provenance(
        script_name="encode_protein", args=args,
        inputs={"shards_dir": args.shards_dir, "esm_dir": args.esm_dir,
                "sae_path": args.sae_path},
        outputs={"output_dir": str(out_dir)},
        summary=(f"GPU {args.gpu}: {len(run_ids)} shards, {total_res:,} "
                 f"residues, lossy={total_lossy}, {elapsed:.0f}s"),
        extra={"total_residues": total_res, "total_lossy": total_lossy,
               "esm_layer": args.esm_layer},
        start_time=start)


if __name__ == "__main__":
    main()
