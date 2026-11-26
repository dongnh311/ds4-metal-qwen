#!/usr/bin/env python3
"""Convert OpenUncensored's Inkling-2-Mini `edit.pt` to a ds4 rank-2 steering file.

`edit.pt` is a ~20 KB torch zip. It holds:

  Q       f32 [2304, 2]  two orthonormal refusal directions
  s_attn  f32 [24]       per-layer attention-output strengths
  s_mlp   f32 [24]       all zero (experts untouched)

The baked checkpoint applies `W' = W - s * Q Q^T W` to the attention output
projections of layers 4..23. At runtime the same edit is

    y' = y - s_l * (q1 q1^T + q2 q2^T) y

This tool writes one row per (layer, rank), already scaled by sqrt(s_l), so a
runtime projection with global scale 1 applies s_l. Layers with s_l == 0 get
zero rows, which ds4 treats as a no-op.

The output is `n_layers * rank * width` little-endian f32, plus a JSON sidecar
with the source hash, scales, norms and orthogonality check. No torch install
is required: the pickle is decoded with a tiny storage shim, then the raw f32
storage files are read directly.

Example:

    python3 dir-steering/tools/inkling2_edit_to_f32.py \
      --in edit.pt \
      --out ds4-metal-data/inkling2-refusal-attn-r2-4-23.f32
"""

from __future__ import annotations

import argparse
import array
import hashlib
import io
import json
import math
import pickle
import struct
import sys
import types
import zipfile
from pathlib import Path


class _StorageRef:
    def __init__(self, key, location, numel):
        self.key = str(key)
        self.location = location
        self.numel = int(numel)


class _TensorRef:
    def __init__(self, storage, offset, size, stride):
        self.storage = storage
        self.offset = int(offset)
        self.size = tuple(int(v) for v in size)
        self.stride = tuple(int(v) for v in stride)


def _install_torch_shim():
    """Teach pickle.loads enough torch to reconstruct tensor descriptors."""
    torch = types.ModuleType("torch")
    utils = types.ModuleType("torch._utils")

    torch.FloatStorage = _StorageRef
    utils._rebuild_tensor_v2 = (
        lambda storage, offset, size, stride, requires_grad=False, backward_hooks=None:
        _TensorRef(storage, offset, size, stride)
    )
    torch._utils = utils
    sys.modules["torch"] = torch
    sys.modules["torch._utils"] = utils


class _Unpickler(pickle.Unpickler):
    def persistent_load(self, pid):
        # ('storage', torch.FloatStorage, key, location, numel)
        return pid[1](pid[2], pid[3], pid[4])


def _archive_root(z: zipfile.ZipFile) -> str:
    for name in z.namelist():
        if name.endswith("/data.pkl"):
            return name[: -len("data.pkl")]
    raise ValueError("edit.pt has no data.pkl")


def _read_tensor(z: zipfile.ZipFile, root: str, t: _TensorRef) -> list[float]:
    raw = z.read(root + "data/" + t.storage.key)
    values = list(struct.unpack("<%df" % (len(raw) // 4), raw))
    if not t.size:
        return [values[t.offset]]
    if len(t.size) == 1:
        return values[t.offset:t.offset + t.size[0] * t.stride[0]:t.stride[0]]
    if len(t.size) == 2:
        rows, cols = t.size
        return [values[t.offset + r * t.stride[0] + c * t.stride[1]]
                for r in range(rows) for c in range(cols)]
    raise ValueError("unsupported tensor rank: %r" % (t.size,))


def _norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", required=True, type=Path,
                    help="OpenUncensored edit.pt")
    ap.add_argument("--out", required=True, type=Path,
                    help="output .f32 (n_layers * rank * width floats)")
    ap.add_argument("--n-layers", type=int, default=24,
                    help="physical layers in the steering bank (default 24)")
    ap.add_argument("--width", type=int, default=2304,
                    help="hidden width (default 2304)")
    ap.add_argument("--rank", type=int, default=2,
                    help="directions per layer (default 2)")
    ap.add_argument("--split-rank1", type=Path, default=None,
                    help="optional directory for q1/q2 unit-row files (experimental)")
    args = ap.parse_args()

    if args.rank != 2:
        raise SystemExit("this edit.pt supplies exactly two directions; use --rank 2")

    _install_torch_shim()
    with zipfile.ZipFile(args.src) as z:
        root = _archive_root(z)
        obj = _Unpickler(io.BytesIO(z.read(root + "data.pkl"))).load()
        q_t = obj["Q"]
        s_attn_t = obj["s_attn"]
        q_values = _read_tensor(z, root, q_t)
        scales = _read_tensor(z, root, s_attn_t)

    if q_t.size != (args.width, args.rank):
        raise SystemExit("Q shape is %r, expected (%d, %d)" %
                         (q_t.size, args.width, args.rank))
    if len(scales) != args.n_layers:
        raise SystemExit("s_attn has %d values, expected %d" % (len(scales), args.n_layers))

    # Q is row-major [width, rank]: row d, column r.
    q = [[q_values[d * args.rank + r] for d in range(args.width)]
         for r in range(args.rank)]
    norms = [_norm(v) for v in q]
    dots = [_dot(q[i], q[j]) for i in range(args.rank) for j in range(i + 1, args.rank)]
    if any(abs(n - 1.0) > 1e-4 for n in norms):
        raise SystemExit("Q is not unit length: %r" % (norms,))
    if any(abs(d) > 1e-4 for d in dots):
        raise SystemExit("Q directions are not orthogonal: %r" % (dots,))

    if any(s < 0.0 or not math.isfinite(s) for s in scales):
        raise SystemExit("s_attn contains a negative or non-finite value")

    bank = array.array("f", [0.0]) * (args.n_layers * args.rank * args.width)
    row_norms = []
    for layer, scale in enumerate(scales):
        root_scale = math.sqrt(scale)
        for r in range(args.rank):
            base = (layer * args.rank + r) * args.width
            if scale:
                for d, value in enumerate(q[r]):
                    bank[base + d] = value * root_scale
            row_norms.append(_norm(bank[base:base + args.width]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as f:
        bank.tofile(f)

    if args.split_rank1:
        args.split_rank1.mkdir(parents=True, exist_ok=True)
        for r in range(args.rank):
            split = array.array("f", [0.0]) * (args.n_layers * args.width)
            for layer, scale in enumerate(scales):
                if not scale:
                    continue
                base = layer * args.width
                for d, value in enumerate(q[r]):
                    split[base + d] = value
            (args.split_rank1 / ("q%d-unit.f32" % (r + 1))).write_bytes(split.tobytes())

    sidecar = {
        "format": "ds4-dir-steering-v2",
        "source": str(args.src),
        "source_sha256": _sha256(args.src),
        "output": str(args.out),
        "output_sha256": _sha256(args.out),
        "n_layers": args.n_layers,
        "width": args.width,
        "rank": args.rank,
        "scaled_rows": True,
        "scales": [float(s) for s in scales],
        "q_norms": norms,
        "q_dot": dots,
        "row_norms": [round(v, 8) for v in row_norms],
        "note": ("rows are sqrt(s_l) * q_r; apply with global scale 1. "
                 "zero rows are no-ops; attention output, layers 4-23"),
    }
    side = args.out.with_suffix(args.out.suffix + ".json")
    side.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")

    print("wrote %s (%d bytes, %d x %d x %d)" %
          (args.out, args.out.stat().st_size, args.n_layers, args.rank, args.width))
    print("scales:", " ".join("%g" % s for s in scales))
    print("Q norms:", " ".join("%.6f" % n for n in norms), "dot:", "%.2e" % (dots[0] if dots else 0.0))
    print("sidecar:", side)


if __name__ == "__main__":
    main()
