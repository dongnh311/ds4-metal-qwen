#!/usr/bin/env python3
"""Convert a DFlash2 drafter for Qwen4-35B-A3B (safetensors, BF16) to the GGUF ds4 loads.

    qwen4_dflash2_gguf.py <checkpoint dir> <out.gguf> [--source REPO --revision REV]

Projections become Q8_0, norms and convolution kernels F32; the selector's
codebooks keep their BF16 bits. Rows that one kernel reads together are stored
together: q|k|v and gate|up of a layer, and every layer's k|v rows once more as
one context projection (the rows a committed token runs)."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np

F32, Q8_0, BF16 = 0, 8, 30
LAYERS, HIDDEN, ALIGN = 5, 2048, 32
EXPECT = {'hidden_size': 2048, 'num_hidden_layers': 5, 'num_attention_heads': 16, 'num_key_value_heads': 2,
          'head_dim': 128, 'intermediate_size': 6144, 'block_size': 8, 'vocab_size': 248320, 'sliding_window': 2048,
          'is_causal': True, 'attention_bias': False, 'rms_norm_eps': 1e-06, 'rope_theta': 10000000}
EXPECT_DFLASH = {'target_layer_ids': [19, 23, 27, 31, 35], 'conv_kernel_size': 2, 'conv_group_size': 16,
                 'selector_rank': 256, 'selector_top_k': 16, 'output_multiplier': 1.0, 'final_logit_softcapping': None,
                 'attention_mode': 'gqa'}


class Checkpoint:
    def __init__(self, path):
        self.raw = np.memmap(path, np.uint8, 'r')
        n = int(self.raw[:8].view('<u8')[0])
        self.index = json.loads(bytes(self.raw[8:8 + n]))
        self.base, self.used = 8 + n, set()

    def bits(self, name, shape):
        t = self.index[name]
        if t['dtype'] != 'BF16' or t['shape'] != list(shape):
            raise SystemExit(f'{name}: expected BF16 {list(shape)}, found {t["dtype"]} {t["shape"]}')
        self.used.add(name)
        a, b = t['data_offsets']
        return np.array(self.raw[self.base + a:self.base + b]).view('<u2').reshape(shape)

    def f32(self, name, *shape):
        return (self.bits(name, shape).astype('<u4') << 16).view('<f4')


def q8_0(x):
    b = x.reshape(-1, 32)
    d = np.abs(b).max(1) / 127.0
    q = np.rint(np.divide(b, d[:, None], out=np.zeros_like(b), where=d[:, None] > 0)).astype(np.int8)
    out = np.empty((len(b), 34), np.uint8)
    out[:, :2] = d.astype('<f2').view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out


def tensors(c):
    """(name, type, shape rows-first, bytes)"""
    proj = lambda name, x: (name, Q8_0, x.shape, q8_0(x))
    plain = lambda name, x: (name, F32, x.shape, x.astype('<f4'))
    yield proj('dflash2.fc.weight', c.f32('fc.weight', HIDDEN, 5 * HIDDEN))
    yield plain('dflash2.ctx_norm.weight', c.f32('hidden_norm.weight', HIDDEN))
    kv = lambda i, k: c.f32(f'layers.{i}.self_attn.{k}_proj.weight', 256, HIDDEN)
    yield proj('dflash2.ctx_kv.weight', np.concatenate([kv(i, k) for i in range(LAYERS) for k in 'kv']))
    yield plain('dflash2.output_norm.weight', c.f32('norm.weight', HIDDEN))
    s = 'candidate_selector.'
    yield proj('dflash2.selector.weight', c.f32(s + 'hidden_projection.weight', 256, HIDDEN))
    for ours, theirs in (('pred', 'predecessor'), ('succ', 'successor')):
        yield f'dflash2.selector_{ours}.weight', BF16, (248320, 256), c.bits(f'{s}{theirs}_codebook', (248320, 256))
    for i in range(LAYERS):
        p, b = f'layers.{i}.', f'dflash2.blk.{i}.'
        yield plain(b + 'attn_norm.weight', c.f32(p + 'input_layernorm.weight', HIDDEN))
        yield proj(b + 'attn_dyn.weight', c.f32(p + 'attention_conv.kernel_projection.weight', 512, HIDDEN))
        yield plain(b + 'attn_conv.weight', c.f32(p + 'attention_conv.base_kernel', 2, 2, HIDDEN).reshape(4, HIDDEN))
        q = c.f32(p + 'self_attn.q_proj.weight', HIDDEN, HIDDEN)
        yield proj(b + 'attn_qkv.weight', np.concatenate([q, kv(i, 'k'), kv(i, 'v')]))
        yield plain(b + 'attn_q_norm.weight', c.f32(p + 'self_attn.q_norm.weight', 128))
        yield plain(b + 'attn_k_norm.weight', c.f32(p + 'self_attn.k_norm.weight', 128))
        yield proj(b + 'attn_output.weight', c.f32(p + 'self_attn.o_proj.weight', HIDDEN, HIDDEN))
        yield plain(b + 'ffn_norm.weight', c.f32(p + 'post_attention_layernorm.weight', HIDDEN))
        yield proj(b + 'ffn_dyn.weight', c.f32(p + 'mlp_conv.kernel_projection.weight', 512, HIDDEN))
        yield plain(b + 'ffn_conv.weight', c.f32(p + 'mlp_conv.base_kernel', 2, 2, HIDDEN).reshape(4, HIDDEN))
        yield proj(b + 'ffn_glu.weight', np.concatenate([c.f32(p + f'mlp.{k}_proj.weight', 6144, HIDDEN) for k in ('gate', 'up')]))
        yield proj(b + 'ffn_down.weight', c.f32(p + 'mlp.down_proj.weight', HIDDEN, 6144))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('checkpoint', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--source', default='RadixArk/Qwen4-35B-A3B-Dflash2')
    ap.add_argument('--revision', default='')
    a = ap.parse_args()
    if a.output.exists():
        raise SystemExit(f'{a.output} exists')
    config = json.loads((a.checkpoint / 'config.json').read_text())
    for have, want in ((config, EXPECT), (config['dflash_config'], EXPECT_DFLASH)):
        for k, v in want.items():
            if have.get(k) != v:
                raise SystemExit(f'config {k}: ds4 runs {v}, the checkpoint has {have.get(k)}')
    if config['architectures'] != ['DFlash2DraftModel'] or set(config['layer_types']) != {'sliding_attention'}:
        raise SystemExit('not a DFlash2 draft with sliding attention')
    c = Checkpoint(a.checkpoint / 'model.safetensors')
    s = lambda x: struct.pack('<Q', len(x.encode())) + x.encode()
    text = lambda k, v: s(k) + struct.pack('<I', 8) + s(v)
    num = lambda k, v: s(k) + struct.pack('<II', 4, v)
    kv = [text('general.architecture', 'qwen4-dflash2'), text('general.name', 'Qwen4-35B-A3B DFlash2 draft'),
          text('general.source.repo', a.source), text('general.source.revision', a.revision),
          num('general.alignment', ALIGN), num('qwen4-dflash2.block_count', LAYERS),
          num('qwen4-dflash2.embedding_length', HIDDEN), num('qwen4-dflash2.vocab_size', 248320),
          num('qwen4-dflash2.block_size', 8), num('qwen4-dflash2.mask_token_id', config['dflash_config']['mask_token_id'])]
    items, offset, infos = list(tensors(c)), 0, []
    unused = set(c.index) - c.used - {'__metadata__'}
    if unused:
        raise SystemExit(f'unread tensors: {sorted(unused)}')
    for name, kind, shape, data in items:
        infos.append(s(name) + struct.pack('<I', len(shape)) + b''.join(struct.pack('<Q', d) for d in reversed(shape)) +
                     struct.pack('<IQ', kind, offset))
        offset += (data.nbytes + ALIGN - 1) // ALIGN * ALIGN
    pending = a.output.with_name(a.output.name + '.incomplete')
    with open(pending, 'xb') as f:
        head = b'GGUF' + struct.pack('<IQQ', 3, len(items), len(kv)) + b''.join(kv) + b''.join(infos)
        f.write(head + b'\0' * (-len(head) % ALIGN))
        for _, _, _, data in items:
            f.write(data.tobytes() + b'\0' * (-data.nbytes % ALIGN))
    pending.rename(a.output)
    print(f'{a.output}: {len(items)} tensors, {a.output.stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
