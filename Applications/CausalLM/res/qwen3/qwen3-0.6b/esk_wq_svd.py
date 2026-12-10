# SPDX-License-Identifier: Apache-2.0

## @file esk_wq_svd.py
## @brief Low-rank W_q factors for the EarlySelectKV low-rank proxy
##
## Same factorization as the official scripts/probe/export_wq_svd_artifacts.py:
##   W_q (out x in, HF q_proj.weight) = U S Vh,  down = Vh[:r]  [r, in],
##   up = U[:, :r] * S[:r]  [out, r],  q = up @ (down @ x).
## The official default stores bf16; NNTrainer runs FP32, so FP32 is stored.
##
## File: b"ESKSVD01", uint32 layers, rank, in, out, then per layer down, up
## (row-major FP32, little-endian), read by ESKRegistry::loadLowRank().
## Pass it as "lowrank_file" with "proxy": "lowrank" in the "earlyselectkv"
## object of nntr_config.json.
##
## Example (Qwen3-0.6B, rank 128):
##   python3 esk_wq_svd.py --safetensors <hf dir>/model.safetensors \
##       --rank 128 --out esk_wq_svd_r128.bin
## The file is read back and, for some layers, ||W - up@down||_F/||W||_F and
## the relative error of up@(down@x) against W@x for random x are printed;
## a full rank (1024 for Qwen3-0.6B) reproduces W to FP32 round-off.

import argparse
import struct

import numpy as np
import torch
from safetensors import safe_open


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--safetensors", required=True,
                    help="HuggingFace model.safetensors of the model")
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=28)
    args = ap.parse_args()

    factors = []
    with safe_open(args.safetensors, framework="pt") as f:
        for layer in range(args.layers):
            w = f.get_tensor(f"model.layers.{layer}.self_attn.q_proj.weight").to(torch.float32)
            u, s, vh = torch.linalg.svd(w, full_matrices=False)
            r = min(args.rank, s.numel())
            down = vh[:r, :].contiguous()
            up = (u[:, :r] * s[:r].unsqueeze(0)).contiguous()
            factors.append((w, down, up))
    out_dim, in_dim = factors[0][0].shape
    rank = factors[0][1].shape[0]
    with open(args.out, "wb") as fo:
        fo.write(b"ESKSVD01")
        fo.write(struct.pack("<4I", args.layers, rank, in_dim, out_dim))
        for _, down, up in factors:
            fo.write(down.numpy().astype("<f4").tobytes())
            fo.write(up.numpy().astype("<f4").tobytes())

    # re-read and check orientation / error
    raw = open(args.out, "rb").read()
    assert raw[:8] == b"ESKSVD01"
    layers, rank_r, in_r, out_r = struct.unpack("<4I", raw[8:24])
    per = rank_r * in_r + out_r * rank_r
    data = np.frombuffer(raw[24:], dtype="<f4")
    assert data.size == layers * per, (data.size, layers * per)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((in_r, 4)).astype(np.float32)
    worst_f, worst_x = 0.0, 0.0
    for layer, (w, _, _) in enumerate(factors):
        d = data[layer * per: layer * per + rank_r * in_r].reshape(rank_r, in_r)
        u = data[layer * per + rank_r * in_r: (layer + 1) * per].reshape(out_r, rank_r)
        wn = w.numpy()
        fro = np.linalg.norm(wn - u @ d) / np.linalg.norm(wn)
        xe = np.linalg.norm(wn @ x - u @ (d @ x)) / np.linalg.norm(wn @ x)
        worst_f, worst_x = max(worst_f, fro), max(worst_x, xe)
        if layer in (0, 1, 14, 27):
            print(f"layer {layer:2d}: ||W-UD||/||W|| = {fro:.4e}, ||Wx-U(Dx)||/||Wx|| = {xe:.4e}")
    print(f"file {args.out}: layers={layers} rank={rank_r} in={in_r} out={out_r} "
          f"bytes={len(raw)} worst_fro={worst_f:.4e} worst_x={worst_x:.4e}")


if __name__ == "__main__":
    main()
