#!/usr/bin/env python3
"""Validate the metadata and tensor map of an Inkling 2 Mini GGUF.

This is the Phase-0 loader probe for the ds4 native port. It reads only the
GGUF header (metadata + tensor infos), never the tensor data, so it is cheap on
an 8-18 GB file. It checks the layout llama.cpp reads in PR #32694/#32704:

    general.architecture = inkling2_loop
    24 physical blocks, loop [6, 18) x 3 passes
    block tensors: attn_*, ffn_*_exps, loop_* for the core, res queries
    token_embd/output padded to 201024

Usage:
    python3 gguf-tools/inkling2_probe.py /path/to/Inkling-2-Mini-UD-Q2_K_XL.gguf
    python3 gguf-tools/inkling2_probe.py model.gguf --json

Exit status: 0 if the layout and required tensors match, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

# GGUF value types
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
           7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_STRING, _ARRAY = 8, 9


class Reader:
    def __init__(self, fp):
        self.fp = fp

    def take(self, fmt):
        n = struct.calcsize(fmt)
        data = self.fp.read(n)
        if len(data) != n:
            raise EOFError("truncated GGUF")
        return struct.unpack(fmt, data)[0]

    def string(self):
        n = self.take("<Q")
        data = self.fp.read(n)
        if len(data) != n:
            raise EOFError("truncated GGUF string")
        return data.decode("utf-8", "replace")

    def value(self, kind):
        if kind == _STRING:
            return self.string()
        if kind == _ARRAY:
            item = self.take("<I")
            n = self.take("<Q")
            # Large tokenizer arrays are strings or scalars. Skip their payload
            # without materializing 200k strings.
            if item == _STRING:
                for _ in range(n):
                    ln = self.take("<Q")
                    self.fp.seek(ln, 1)
                return {"array": "strings", "count": n}
            if item in _SCALAR:
                size = struct.calcsize(_SCALAR[item])
                self.fp.seek(n * size, 1)
                return {"array": "scalars", "count": n}
            raise ValueError("unsupported array item type %d" % item)
        if kind not in _SCALAR:
            raise ValueError("unknown GGUF value type %d" % kind)
        return self.take(_SCALAR[kind])


REQUIRED_COMMON = (
    "attn_gate.weight", "attn_k.weight", "attn_k_conv.weight",
    "attn_output.weight", "attn_post_conv.weight", "attn_q.weight",
    "attn_q_clip.weight", "attn_rel.weight", "attn_rel_bias.weight",
    "attn_rel_clip.weight", "attn_sink_proj.weight", "attn_v.weight",
    "attn_v_conv.weight", "exp_probs_b.bias",
    "ffn_down_exps.weight", "ffn_gate_inp.weight",
    "ffn_gate_up_exps.weight", "ffn_norm.weight", "ffn_post_conv.weight",
    "ffn_res_query.weight",
)
# Per-expert scale tensors exist only for quant types that store them
# separately (for example some IQ/NVFP4 mixes). Types with an inline scale do
# not need them, so their absence is not a layout error.
OPTIONAL_COMMON = ("ffn_down_exps.scale", "ffn_gate_up_exps.scale")
REQUIRED_FULL_ATTN = (
    "attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight",
    "attn_k_conv_proj.weight", "attn_v_conv_proj.weight",
)
REQUIRED_LOOP = (
    "loop_msg_query.weight",
    "loop_q_ctrl_down.weight", "loop_q_ctrl_gain.weight", "loop_q_ctrl_forget.weight",
    "loop_k_ctrl_down.weight", "loop_k_ctrl_gain.weight", "loop_k_ctrl_forget.weight",
    "loop_v_ctrl_down.weight", "loop_v_ctrl_gain.weight", "loop_v_ctrl_forget.weight",
    "loop_ffn_ctrl_down.weight", "loop_ffn_ctrl_gain.weight", "loop_ffn_ctrl_forget.weight",
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("--json", action="store_true", help="machine-readable result")
    args = ap.parse_args()

    with args.model.open("rb") as fp:
        r = Reader(fp)
        if r.fp.read(4) != b"GGUF":
            raise SystemExit("not a GGUF file")
        version = r.take("<I")
        if version not in (2, 3):
            raise SystemExit("unsupported GGUF version %d" % version)
        n_tensors = r.take("<Q")
        n_kv = r.take("<Q")

        meta = {}
        for _ in range(n_kv):
            key = r.string()
            kind = r.take("<I")
            value = r.value(kind)
            if (key.startswith("inkling2_loop.") or
                    key in ("general.architecture", "general.name", "general.size_label")):
                meta[key] = value

        tensors = {}
        for _ in range(n_tensors):
            name = r.string()
            nd = r.take("<I")
            dims = [r.take("<Q") for _ in range(nd)]
            typ = r.take("<I")
            _off = r.take("<Q")
            tensors[name] = {"dims": dims, "type": typ}

    arch = meta.get("general.architecture")
    blocks = int(meta.get("inkling2_loop.block_count", 0) or 0)
    loop_start = int(meta.get("inkling2_loop.loop.start", 0) or 0)
    loop_end = int(meta.get("inkling2_loop.loop.end", 0) or 0)
    loop_count = int(meta.get("inkling2_loop.loop.count", 0) or 0)
    n_embd = int(meta.get("inkling2_loop.embedding_length", 0) or 0)
    n_vocab = int(meta.get("inkling2_loop.vocab_size", 0) or 0)
    n_vocab_unpadded = int(meta.get("inkling2_loop.vocab_size_unpadded", 0) or 0)
    pattern = meta.get("inkling2_loop.attention.sliding_window_pattern")
    # The probe skips array payloads, so the pattern count is all we have. A
    # real loader validates the values; here we require the count to match.
    pattern_count = pattern.get("count") if isinstance(pattern, dict) else None

    problems = []
    if arch != "inkling2_loop":
        problems.append("general.architecture is %r, expected 'inkling2_loop'" % arch)
    if blocks != 24:
        problems.append("block_count is %r, expected 24" % blocks)
    if (loop_start, loop_end, loop_count) != (6, 18, 3):
        problems.append("loop is [%r,%r) x%r, expected [6,18) x3" %
                        (loop_start, loop_end, loop_count))
    if n_embd != 2304:
        problems.append("embedding_length is %r, expected 2304" % n_embd)
    if n_vocab != 201024 or n_vocab_unpadded != 200058:
        problems.append("vocab is %r/%r, expected 201024/200058" %
                        (n_vocab, n_vocab_unpadded))
    if pattern_count is not None and pattern_count != blocks:
        problems.append("sliding_window_pattern has %r entries, expected %d" %
                        (pattern_count, blocks))

    missing = []
    optional_missing = []
    for name in ("token_embd.weight", "token_embd_norm.weight",
                 "output.weight", "output_norm.weight", "output_res_query.weight"):
        if name not in tensors:
            missing.append(name)

    # Full-attention layers are the complement of the SWA pattern. The pattern
    # values are not materialized by this probe, so infer from the tensors:
    # a block with attn_q_inp_norm is a full-attention layer.
    for il in range(blocks):
        prefix = "blk.%d." % il
        for suffix in REQUIRED_COMMON:
            if prefix + suffix not in tensors:
                missing.append(prefix + suffix)
        for suffix in OPTIONAL_COMMON:
            if prefix + suffix not in tensors:
                optional_missing.append(prefix + suffix)
        if il > 0 and prefix + "attn_res_query.weight" not in tensors:
            missing.append(prefix + "attn_res_query.weight")
        if prefix + "attn_q_inp_norm.weight" in tensors:
            for suffix in REQUIRED_FULL_ATTN:
                if prefix + suffix not in tensors:
                    missing.append(prefix + suffix)
        elif prefix + "attn_norm.weight" not in tensors:
            missing.append(prefix + "attn_norm.weight")
    for il in range(loop_start, loop_end):
        prefix = "blk.%d." % il
        for suffix in REQUIRED_LOOP:
            if prefix + suffix not in tensors:
                missing.append(prefix + suffix)

    result = {
        "model": str(args.model),
        "gguf_version": version,
        "architecture": arch,
        "tensor_count": len(tensors),
        "blocks": blocks,
        "loop": {"start": loop_start, "end": loop_end, "count": loop_count},
        "n_embd": n_embd,
        "n_vocab": n_vocab,
        "n_vocab_unpadded": n_vocab_unpadded,
        "missing": sorted(set(missing)),
        "optional_missing": sorted(set(optional_missing)),
        "problems": problems,
        "ok": not problems and not missing,
        "metadata": meta,
    }

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print("model      :", args.model)
        print("gguf       : v%d, %d tensors" % (version, len(tensors)))
        print("arch       :", arch)
        print("blocks     :", blocks, "| loop [%d,%d) x%d" %
              (loop_start, loop_end, loop_count))
        print("hidden     :", n_embd, "| vocab", n_vocab, "/", n_vocab_unpadded)
        print("tensor map :", "OK" if not missing else "%d missing" % len(set(missing)))
        for p in problems:
            print("problem    :", p)
        if result["optional_missing"]:
            print("optional   :", len(result["optional_missing"]),
                  "inline-scale expert tensors (not an error)")
        for name in result["missing"][:20]:
            print("missing    :", name)
        if len(result["missing"]) > 20:
            print("missing    : ... %d more" % (len(result["missing"]) - 20))

    raise SystemExit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
