"""Reading LoRA files: which layers they change, whether a model has those layers, and how strongly they apply.

Tools that make LoRAs name the same layers differently, and note the strength in different places. The engines each
understand only some of that, and skip the rest without a word. So a job never uses the user's file itself, but a copy
written here, with the model's own layer names and one strength per layer (`write_copy`).

Only the names, sizes and notes are looked at. The numbers are moved, never calculated with, so this needs no PyTorch.
"""

from __future__ import annotations

import json
import math
import re
import struct
import threading
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

from .errors import Cancelled, RunnerError

if TYPE_CHECKING:  # The models import this file.
    from .models.base import LoraUse, Version

MAX_HEADER_BYTES = 100 * 1024**2
ITEM_BYTES = {"F64": 8, "I64": 8, "F32": 4, "I32": 4, "F16": 2, "BF16": 2, "I16": 2, "F8_E4M3": 1, "I8": 1, "U8": 1,
              "BOOL": 1}
# What the time layers of H3 read: the full model a wide vector, the pruned one a few numbers.
H3_TIME_WIDTH, H3_PRUNED_TIME_WIDTH = 2688, 8

SIDE = re.compile(
    r"(?P<layer>.+?)[._](?:(?P<down>lora_A|lora_down|lora\.down|lora_linear_layer\.down)"
    r"|(?P<up>lora_B|lora_up|lora\.up|lora_linear_layer\.up))(?:\.[^.]+)?\.weight"
)
PREFIXES = ("base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.", "lora_unet_",
            "lora_transformer_", "lycoris_")
# Other kinds of small model files. The engines do not support them.
OTHER_KINDS = {"dora_scale": "DoRA", "lora_magnitude_vector": "DoRA", "lokr_": "LoKr", "hada_": "LoHa",
               "lora_mid": "LoCon"}


class LoraError(RunnerError):
    """A LoRA that cannot be used, with the reason."""

    code = "lora_unusable"
    retryable = False


@dataclass(frozen=True)
class Tensor:
    dtype: str
    shape: tuple[int, ...]
    start: int
    bytes: int


@dataclass(frozen=True)
class Place:
    """Where a layer of a LoRA belongs in the model."""

    layer: str
    # 0, 1 or 2 when it is only the q, k or v third of a layer that holds all three.
    third: int | None = None
    # The tool stores the two halves of the output the other way round.
    halves_swapped: bool = False


@dataclass(frozen=True)
class Base:
    """One set of trained weights that LoRAs are made for. Precisions of it share their LoRAs."""

    id: str
    name: str
    # Civitai's name for it.
    civitai: str
    # Layer -> (outputs, inputs). For H3's time layers, the inputs of the full model.
    layers: dict[str, tuple[int, int]] = field(repr=False)
    places: dict[str, Place] = field(repr=False)
    # Names some tools use for two layers in one -> the layers its outputs belong to, the first half first.
    joined: dict[str, tuple[str, str]] = field(default_factory=dict, repr=False)

    @cached_property
    def flat_places(self) -> dict[str, Place]:
        """Some tools write every dot as an underscore."""
        return {name.replace(".", "_"): place for name, place in self.places.items()}

    @cached_property
    def flat_joined(self) -> dict[str, tuple[str, str]]:
        return {name.replace(".", "_"): layers for name, layers in self.joined.items()}

    def find(self, name: str) -> Place | None:
        name = _without_prefix(name)
        return self.places.get(name) or self.flat_places.get(name)

    def split(self, part: Part) -> list[Part]:
        """A pair for two layers in one as a pair for each. Both read the same inputs."""
        name = _without_prefix(part.name)
        layers = self.joined.get(name) or self.flat_joined.get(name)
        rows, rank = part.up.shape
        if not layers or rows % 2:
            return [part]
        half = part.up.bytes // 2  # The rows are stored one after the other.
        return [replace(part, name=layer, up=replace(part.up, shape=(rows // 2, rank), bytes=half,
                                                     start=part.up.start + number * half))
                for number, layer in enumerate(layers)]


def _without_prefix(name: str) -> str:
    stripped = True
    while stripped:
        stripped = False
        for prefix in PREFIXES:
            if name.startswith(prefix):
                name, stripped = name.removeprefix(prefix), True
    return name


def _h3(id: str, name: str) -> Base:
    layers, places = {}, {}

    def add(layer: str, size: tuple[int, int], *names: str, others: dict[str, Place] | None = None) -> None:
        layers[layer] = size
        places.update({known: Place(layer) for known in (layer, *names)})
        places.update(others or {})

    blocks = [(f"blocks.{n}", f"transformer_blocks.{n}") for n in range(50)]
    refiners = [(f"token_refiner.blocks.{n}", f"token_refiner.refiner_blocks.{n}") for n in range(2)]
    for own, theirs in blocks + refiners:
        joined, first = f"{own}.attn.qkv_proj", f"{own}.mlp.fc1"
        both = (own, theirs)
        # Three layers side by side, each a third of the outputs: all of q, then all of k, then all of v. This is how
        # ComfyUI, mlx-serve, and every H3 file the runner uses on NVIDIA hold them. MiniMax's own files alternate.
        add(joined, (21504, 5376), f"{theirs}.attn.qkv_proj", others={
            f"{block}.attn.to_{letter}": Place(joined, third=third)
            for block in both for third, letter in enumerate("qkv")
        })
        add(f"{own}.attn.out_proj", (5376, 7168),
            f"{theirs}.attn.out_proj", *(f"{block}.attn.to_out{end}" for block in both for end in (".0", "")))
        add(first, (28672, 5376), f"{theirs}.mlp.fc1", others={
            f"{block}.ff.net.0.proj": Place(first, halves_swapped=True) for block in both
        })
        add(f"{own}.mlp.fc2", (5376, 14336), f"{theirs}.mlp.fc2", *(f"{block}.ff.net.2" for block in both))
    for own, theirs in blocks:
        add(f"{own}.adaln_proj.linear", (96768, H3_TIME_WIDTH), f"{theirs}.adaln_proj.linear")
    add("final_layer.adaln_proj.linear", (10752, H3_TIME_WIDTH), "norm_out.linear")
    return Base(id, name, "MiniMax H3", layers, places)


def _ltx() -> Base:
    video, audio = 4096, 2048
    # Attention layer -> (what asks, what is looked at, the width inside).
    attention = {
        "attn1": (video, video, video), "attn2": (video, video, video),
        "audio_attn1": (audio, audio, audio), "audio_attn2": (audio, audio, audio),
        "audio_to_video_attn": (video, audio, audio), "video_to_audio_attn": (audio, video, audio),
    }
    layers, places = {}, {}

    def add(layer: str, size: tuple[int, int], *names: str) -> None:
        layers[layer] = size
        for known in (layer, *names):
            places[known] = Place(layer)

    for number in range(48):
        block = f"transformer_blocks.{number}"
        for name, (asks, seen, inside) in attention.items():
            add(f"{block}.{name}.to_q", (inside, asks))
            add(f"{block}.{name}.to_k", (inside, seen))
            add(f"{block}.{name}.to_v", (inside, seen))
            add(f"{block}.{name}.to_out", (asks, inside), f"{block}.{name}.to_out.0")
            add(f"{block}.{name}.to_gate_logits", (32, asks))
        for name, width in (("ff", video), ("audio_ff", audio)):
            add(f"{block}.{name}.proj_in", (4 * width, width), f"{block}.{name}.net.0.proj")
            add(f"{block}.{name}.proj_out", (width, 4 * width), f"{block}.{name}.net.2")
    return Base("ltx-2.5", "LTX-2.5 Video", "LTXV 2.5", layers, places)


def _qwen_image() -> Base:
    width, inside = 4096, 12288
    layers, places, joined = {}, {}, {}
    for number in range(32):
        block = f"transformer_blocks.{number}"
        for letter in "qkv":
            layers[f"{block}.attn.to_{letter}"] = (width, width)
        layers[f"{block}.attn.to_out.0"] = (width, width)
        places[f"{block}.attn.to_out"] = Place(f"{block}.attn.to_out.0")
        gate, up = f"{block}.img_mlp.gate_layer", f"{block}.img_mlp.proj"
        layers[gate] = layers[up] = (inside, width)
        layers[f"{block}.img_mlp.out"] = (width, inside)
        # ComfyUI and AI Toolkit hold the two as one.
        joined[f"{block}.img_mlp.gate_up"] = (gate, up)
    places.update({layer: Place(layer) for layer in layers})
    return Base("qwen-image-2.1", "Qwen Image 2.1", "Qwen 2.1", layers, places, joined)


BASES: dict[str, Base] = {base.id: base for base in (
    _h3("minimax-h3-ref2va", "MiniMax H3 Video with reference images"),
    _h3("minimax-h3-fl2va", "MiniMax H3 Video with a start and end frame"),
    _ltx(),
    _qwen_image(),
)}


@dataclass(frozen=True)
class Part:
    """One pair of matrices in the file."""

    name: str
    down: Tensor
    up: Tensor
    # What the product of the two is multiplied by.
    scale: float

    @property
    def rank(self) -> int:
        return self.down.shape[0]


@dataclass
class LoraFile:
    path: Path
    notes: dict[str, str]
    parts: list[Part]
    # Tensors that are not half of a pair, by name. They cannot be used.
    leftover: list[str]


@dataclass
class Fit:
    """How a LoRA compares with a base."""

    # Layer of the model -> what the file has for it.
    layers: dict[str, list[tuple[Place, Part]]]
    # Names of what does not fit.
    unfit: list[str]
    # The inputs of its time layers, if it has any. They fit only the full or only the pruned H3.
    time_width: int | None = None

    @property
    def only_time(self) -> bool:
        return all(is_time_layer(layer) for layer in self.layers)


def is_time_layer(layer: str) -> bool:
    return layer.endswith("adaln_proj.linear")


def read_header(path: Path) -> tuple[dict[str, str], dict[str, Tensor]]:
    """The notes and the tensors of a .safetensors file. Nothing in the header is trusted before it is checked."""
    try:
        total = path.stat().st_size
        with path.open("rb") as file:
            start = file.read(8)
            length = struct.unpack("<Q", start)[0] if len(start) == 8 else 0
            if not 2 <= length <= min(MAX_HEADER_BYTES, total - 8):
                raise ValueError("its header has an impossible size")
            raw = json.loads(file.read(length))
        if not isinstance(raw, dict):
            raise ValueError("its header is not a list of tensors")
        notes = raw.pop("__metadata__", None) or {}
        if not isinstance(notes, dict):
            raise ValueError("its notes are not readable")
        data = 8 + length
        tensors = {name: _tensor(name, entry, data, total) for name, entry in raw.items()}
    except OSError as error:
        raise LoraError(f"Cannot read {path}: {error.strerror or error}") from error
    except (ValueError, TypeError, KeyError, RecursionError) as error:
        raise LoraError(f"{path.name} is not a usable .safetensors file: {error}") from error
    return {str(key): str(value) for key, value in notes.items()}, tensors


def _tensor(name: str, entry: dict, data: int, total: int) -> Tensor:
    shape, (begin, end) = tuple(entry["shape"]), entry["data_offsets"]
    if not all(type(number) is int and number >= 0 for number in (*shape, begin, end)):
        raise ValueError(f"the size of {name[:100]} is not a number")
    if entry["dtype"] not in ITEM_BYTES:
        raise ValueError(f"{name[:100]} is stored as {str(entry['dtype'])[:20]}, which is not supported")
    if begin > end or data + end > total or end - begin != math.prod(shape) * ITEM_BYTES[entry["dtype"]]:
        raise ValueError(f"{name[:100]} does not match its size. The file may be damaged or cut off")
    return Tensor(entry["dtype"], shape, data + begin, end - begin)


def read(path: Path) -> LoraFile:
    """Find the pairs of matrices in a file. Raises LoraError if it is something other than a LoRA."""
    notes, tensors = read_header(path)
    for mark, kind in OTHER_KINDS.items():
        if any(mark in name for name in tensors):
            raise LoraError(f"{path.name} is a {kind}, which the engines do not support. Only LoRA works")
    sides: dict[str, dict[str, Tensor]] = {}
    leftover = []
    for name, tensor in tensors.items():
        if found := SIDE.fullmatch(name):
            side = "down" if found["down"] else "up"
            if side in sides.setdefault(found["layer"], {}):
                raise LoraError(f"{path.name} has two versions of {found['layer']}")
            sides[found["layer"]][side] = tensor
        elif not name.endswith(".alpha"):
            leftover.append(name)
    parts = []
    with path.open("rb") as file:
        for layer, pair in sides.items():
            down, up = pair.get("down"), pair.get("up")
            if not down or not up or len(down.shape) != 2 or len(up.shape) != 2 or down.shape[0] != up.shape[1] \
                    or not down.shape[0] or down.dtype != up.dtype:
                leftover.append(layer)
                continue
            stored = tensors.get(f"{layer}.alpha")
            alpha = _number(file, stored) if stored else None
            parts.append(Part(layer, down, up, _scale(notes, alpha, down.shape[0], path)))
    if not parts:
        raise LoraError(f"{path.name} is not a LoRA: it has no pairs of LoRA layers")
    return LoraFile(path, notes, parts, leftover)


def _number(file: BinaryIO, tensor: Tensor) -> float:
    if math.prod(tensor.shape) != 1:
        raise LoraError("The LoRA's alpha is not a single number")
    file.seek(tensor.start)
    raw = file.read(tensor.bytes)
    if tensor.dtype == "BF16":  # The upper half of an F32.
        return struct.unpack("<f", b"\0\0" + raw)[0]
    kinds = {"F64": "<d", "F32": "<f", "F16": "<e", "I64": "<q", "I32": "<i", "I16": "<h", "I8": "<b", "U8": "<B"}
    if tensor.dtype not in kinds:
        raise LoraError(f"The LoRA's alpha is stored as {tensor.dtype}, which is not supported")
    return float(struct.unpack(kinds[tensor.dtype], raw)[0])


def _scale(notes: dict[str, str], alpha: float | None, rank: int, path: Path) -> float:
    """How strongly a pair is meant to apply: alpha / rank. Without an alpha, as it is."""
    try:
        if alpha is not None:
            scale = alpha / rank
        else:
            scale = _scale_in_notes(notes, rank)
        if not math.isfinite(scale):
            raise ValueError
        return scale
    except (ValueError, TypeError, AttributeError, ZeroDivisionError):
        raise LoraError(f"{path.name} does not say clearly how strongly to apply it") from None


def _scale_in_notes(notes: dict[str, str], rank: int) -> float:
    found: dict = notes
    if packed := notes.get("lora_adapter_metadata"):
        packed = json.loads(packed)
        # Diffusers puts the name of the model part in front of each setting.
        found = {str(key).removeprefix("transformer."): value for key, value in packed.items()}
    if (alpha := found.get("lora_alpha")) is not None:
        trained = float(found.get("r") or found.get("lora_rank") or found.get("rank") or rank)
        root = str(found.get("use_rslora", "")).lower() == "true"
        return float(alpha) / (math.sqrt(trained) if root else trained)
    if (alpha := notes.get("ss_network_alpha")) not in (None, "None"):
        return float(alpha) / float(notes.get("ss_network_dim") or rank)
    if (alpha := notes.get("alpha")) is not None:  # LightX2V.
        return float(alpha) / rank
    return 1.0


def compare(lora: LoraFile, base: Base) -> Fit:
    """Match every pair with a layer of the model by name and size."""
    fit = Fit({}, list(lora.leftover))
    widths = set()
    for part in (piece for whole in lora.parts for piece in base.split(whole)):
        place = base.find(part.name)
        if place is None:
            fit.unfit.append(part.name)
            continue
        outputs, inputs = base.layers[place.layer]
        if place.third is not None:
            outputs //= 3
        allowed = {inputs}
        if is_time_layer(place.layer):
            allowed.add(H3_PRUNED_TIME_WIDTH)
        if part.up.shape[0] != outputs or part.down.shape[1] not in allowed:
            fit.unfit.append(part.name)
            continue
        if is_time_layer(place.layer):
            widths.add(part.down.shape[1])
        fit.layers.setdefault(place.layer, []).append((place, part))
    if len(widths) > 1:
        raise LoraError(f"{lora.path.name} mixes layers of the full and the pruned H3")
    fit.time_width = widths.pop() if widths else None
    for layer, found in fit.layers.items():
        thirds = [place.third for place, _ in found]
        if len(found) > 1 and (None in thirds or len(set(thirds)) != len(thirds)):
            raise LoraError(f"{lora.path.name} changes {layer} twice")
        if len({(part.down.dtype, part.scale) for _, part in found}) > 1:
            raise LoraError(f"{lora.path.name} applies the q, k and v of {layer} at different strengths, "
                            "which cannot be joined into one layer")
    return fit


def write_copy(source: Path, target: Path, base_id: str, time_width: int | None = None, *, complete: bool = False,
               cancel: threading.Event | None = None) -> int:
    """Write the part of a LoRA that fits, in the form every engine reads right. Returns the number of layers.

    `time_width` is what the time layers of this version of the model read. Others are left out.
    With `complete`, nothing may be left out.
    """
    lora = read(source)
    fit = compare(lora, BASES[base_id])
    wanted = {
        layer: sorted(found, key=lambda item: item[0].third or 0) for layer, found in fit.layers.items()
        if not is_time_layer(layer) or fit.time_width == time_width
    }
    if complete and (fit.unfit or len(wanted) != len(fit.layers)):
        raise LoraError(f"{source.name} does not fit the model completely")
    if not wanted:
        raise LoraError(f"No layer of {source.name} fits this version of the model")

    header, offset = {}, 0

    def entry(name: str, dtype: str, shape: list[int]) -> None:
        nonlocal offset
        size = math.prod(shape) * ITEM_BYTES[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size

    ranks = {layer: sum(part.rank for _, part in found) for layer, found in wanted.items()}
    for layer in wanted:  # First, because the larger kind of number has to start on an address it divides.
        entry(f"{layer}.alpha", "F32", [])
    for layer, found in wanted.items():
        first = found[0][1]
        entry(f"{layer}.lora_A.weight", first.down.dtype, [ranks[layer], first.down.shape[1]])
        entry(f"{layer}.lora_B.weight", first.up.dtype, [BASES[base_id].layers[layer][0], ranks[layer]])
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    with source.open("rb") as file, target.open("xb") as out:
        out.write(struct.pack("<Q", len(text)) + text)
        for layer, found in wanted.items():
            out.write(struct.pack("<f", found[0][1].scale * ranks[layer]))
        for found in wanted.values():
            if cancel and cancel.is_set():
                raise Cancelled
            for _, part in found:
                out.write(_read(file, part.down))
            for piece in _outputs(file, found):
                out.write(piece)
    return len(wanted)


def write_copies(version: Version, loras: Iterable[LoraUse], work: Path, cancel: threading.Event) -> list[dict]:
    """The LoRAs of a job as files its engine reads right, with only the user's own strength left to apply."""
    copies = []
    for number, lora in enumerate(loras, 1):
        path = work / f"lora-{number}.safetensors"
        layers = write_copy(lora.path, path, version.lora_base, time_width(version), cancel=cancel)
        copies.append({"path": str(path), "strength": lora.strength, "layers": layers})
    return copies


def time_width(version: Version) -> int:
    return H3_PRUNED_TIME_WIDTH if version.pruned else H3_TIME_WIDTH


def _read(file: BinaryIO, tensor: Tensor) -> bytes:
    file.seek(tensor.start)
    data = file.read(tensor.bytes)
    if len(data) != tensor.bytes:
        raise LoraError("The LoRA file ended early")
    return data


def _outputs(file: BinaryIO, found: list[tuple[Place, Part]]) -> Iterator[bytes]:
    """The second matrix of a layer, one row for each output."""
    if found[0][0].third is None:
        place, part = found[0]
        data = _read(file, part.up)
        if place.halves_swapped:
            half = len(data) // 2
            data = data[half:] + data[:half]
        yield data
        return
    # q, k and v each only touch their own third of the outputs, and read their own columns.
    item = ITEM_BYTES[found[0][1].up.dtype]
    total = sum(part.rank for _, part in found) * item
    rows = found[0][1].up.shape[0]
    by_third = {place.third: part for place, part in found}
    before = 0
    for third in range(3):
        part = by_third.get(third)
        if part is None:
            yield bytes(rows * total)
            continue
        data, width = _read(file, part.up), part.rank * item
        left, right = bytes(before), bytes(total - before - width)
        yield b"".join(left + data[at:at + width] + right for at in range(0, len(data), width))
        before += width
