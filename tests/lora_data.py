"""Small LoRA files for the tests, written without PyTorch."""

import json
import math
import struct


def write(path, tensors, notes=None):
    """`tensors` maps a name to (dtype, shape, bytes or None for zeros)."""
    header, data = {"__metadata__": notes} if notes else {}, b""
    for name, (dtype, shape, content) in tensors.items():
        size = math.prod(shape) * {"F32": 4, "F16": 2, "BF16": 2, "I64": 8}[dtype]
        content = bytes(size) if content is None else content
        assert len(content) == size
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [len(data), len(data) + size]}
        data += content
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + data)
    return path


def pair(layer, outputs, inputs, rank=1, names=("lora_A", "lora_B"), fill=0, alpha=None):
    """Both halves of a layer, every byte of them `fill`."""
    down, up = names
    tensors = {f"{layer}.{down}.weight": ("BF16", (rank, inputs), bytes([fill]) * (2 * rank * inputs)),
               f"{layer}.{up}.weight": ("BF16", (outputs, rank), bytes([fill]) * (2 * rank * outputs))}
    if alpha is not None:
        tensors[f"{layer}.alpha"] = ("F32", (), struct.pack("<f", alpha))
    return tensors


def h3_lora(rank=1, letters="qkv", **options):
    """The attention of one block, in three separate layers. Each letter is filled with its number, from 1."""
    return {name: tensor for number, letter in enumerate("qkv", 1) if letter in letters for name, tensor in
            pair(f"transformer_blocks.0.attn.to_{letter}", 7168, 5376, rank, fill=number, **options).items()}


def ltx_lora(**options):
    return pair("diffusion_model.transformer_blocks.0.attn1.to_q", 4096, 4096, **options)


def tensor(path, name):
    """(shape, bytes) of a tensor in a file."""
    raw = path.read_bytes()
    length = struct.unpack("<Q", raw[:8])[0]
    entry = json.loads(raw[8:8 + length])[name]
    begin, end = entry["data_offsets"]
    return entry["shape"], raw[8 + length + begin:8 + length + end]
