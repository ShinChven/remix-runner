import json
import struct

import pytest
from lora_data import h3_lora, ltx_lora, pair, tensor, write

from remix_runner import lora_files
from remix_runner.lora_files import BASES, H3_PRUNED_TIME_WIDTH, H3_TIME_WIDTH, LoraError, compare, read, write_copy
from remix_runner.models import all_versions

H3, LTX = BASES["minimax-h3-ref2va"], BASES["ltx-2.5"]


def scale(tmp_path, notes=None, alpha=None, rank=128):
    [part] = read(write(tmp_path / "a.safetensors", ltx_lora(rank=rank, alpha=alpha), notes)).parts
    return part.scale


def test_the_versions_that_take_loras():
    bases = {version.key: version.lora_base for _, version in all_versions()}
    assert set(bases.values()) == {None, *BASES}
    assert bases["minimax-h3-video@flash-int8"] is bases["minimax-h3-video@flash-frames-int8"] is None
    assert bases["minimax-h3-video@int4"] == "minimax-h3-ref2va"
    assert bases["minimax-h3-video@frames-int4"] == "minimax-h3-fl2va"


@pytest.mark.parametrize("name", [
    "blocks.3.mlp.fc2", "diffusion_model.blocks.3.mlp.fc2", "transformer.transformer_blocks.3.ff.net.2",
    "base_model.model.transformer_blocks.3.ff.net.2", "lora_unet_blocks_3_mlp_fc2",
])
def test_layer_names_of_different_tools_are_understood(name):
    assert H3.find(name).layer == "blocks.3.mlp.fc2"


@pytest.mark.parametrize("names", [
    ("lora_A", "lora_B"), ("lora_down", "lora_up"), ("lora.down", "lora.up"), ("lora_A.default", "lora_B.default"),
])
def test_both_halves_are_found_in_every_style(tmp_path, names):
    lora = read(write(tmp_path / "a.safetensors", ltx_lora(names=names)))
    assert not lora.leftover and compare(lora, LTX).layers.keys() == {"transformer_blocks.0.attn1.to_q"}


def test_strength_comes_from_the_layer_or_the_notes(tmp_path):
    assert scale(tmp_path) == 1
    assert scale(tmp_path, alpha=64) == 0.5
    assert scale(tmp_path, {"alpha": "8"}) == 0.0625  # LightX2V.
    assert scale(tmp_path, {"alpha": "8"}, alpha=64) == 0.5
    assert scale(tmp_path, {"ss_network_alpha": "32", "ss_network_dim": "128"}) == 0.25
    packed = {"transformer.lora_alpha": 16, "transformer.r": 64}
    assert scale(tmp_path, {"lora_adapter_metadata": json.dumps(packed)}) == 0.25
    packed["transformer.use_rslora"] = True
    assert scale(tmp_path, {"lora_adapter_metadata": json.dumps(packed)}) == 2
    with pytest.raises(LoraError, match="how strongly"):
        scale(tmp_path, {"alpha": "much"})


def test_a_lora_for_another_model_does_not_fit(tmp_path):
    lora = read(write(tmp_path / "a.safetensors", ltx_lora()))
    fit = compare(lora, H3)
    assert not fit.layers and len(fit.unfit) == 1
    # The same name, but the size of another model.
    small = read(write(tmp_path / "b.safetensors", pair("blocks.0.mlp.fc2", 1024, 4096)))
    assert compare(small, H3).unfit == ["blocks.0.mlp.fc2"]


@pytest.mark.parametrize("damage", [
    lambda raw: raw[:-1], lambda raw: raw[:20], lambda raw: b"", lambda raw: b"PK" + raw,
    lambda raw: struct.pack("<Q", 2**60) + raw[8:],
])
def test_damaged_files_are_refused(tmp_path, damage):
    path = write(tmp_path / "a.safetensors", ltx_lora())
    path.write_bytes(damage(path.read_bytes()))
    with pytest.raises(LoraError, match="not a usable"):
        read(path)


@pytest.mark.parametrize("name, message", [
    ("x.dora_scale", "DoRA"), ("x.lokr_w1", "LoKr"), ("x.hada_w1_a", "LoHa"), ("x.weight", "not a LoRA"),
])
def test_other_kinds_of_files_are_refused(tmp_path, name, message):
    with pytest.raises(LoraError, match=message):
        read(write(tmp_path / "a.safetensors", {name: ("F32", (1,), None)}))


def test_q_k_and_v_are_joined_in_the_order_the_model_has(tmp_path):
    source, copy = write(tmp_path / "a.safetensors", h3_lora(alpha=0.5)), tmp_path / "copy.safetensors"
    assert write_copy(source, copy, H3.id, H3_TIME_WIDTH) == 1
    shape, down = tensor(copy, "blocks.0.attn.qkv_proj.lora_A.weight")
    assert shape == [3, 5376] and down == b"".join(bytes([n]) * 2 * 5376 for n in (1, 2, 3))
    shape, up = tensor(copy, "blocks.0.attn.qkv_proj.lora_B.weight")
    assert shape == [21504, 3]
    # All rows of q, then all of k, then all of v. Each reads only its own column.
    rows = b"\1\1\0\0\0\0" * 7168, b"\0\0\2\2\0\0" * 7168, b"\0\0\0\0\3\3" * 7168
    assert up == b"".join(rows)
    [part] = read(copy).parts
    assert part.scale == 0.5  # As in the file, although the rank is now 3.


def test_a_missing_third_changes_nothing(tmp_path):
    source, copy = write(tmp_path / "a.safetensors", h3_lora(letters="qv")), tmp_path / "copy.safetensors"
    write_copy(source, copy, H3.id, H3_TIME_WIDTH)
    shape, up = tensor(copy, "blocks.0.attn.qkv_proj.lora_B.weight")
    assert shape == [21504, 2] and not any(up[7168 * 4:2 * 7168 * 4])


def test_the_halves_of_the_first_mlp_layer_are_put_in_order(tmp_path):
    tensors = pair("transformer_blocks.0.ff.net.0.proj", 28672, 5376)
    name = "transformer_blocks.0.ff.net.0.proj.lora_B.weight"
    tensors[name] = ("BF16", (28672, 1), b"\1" * 28672 + b"\2" * 28672)
    copy = tmp_path / "copy.safetensors"
    write_copy(write(tmp_path / "a.safetensors", tensors), copy, H3.id, H3_TIME_WIDTH)
    assert tensor(copy, "blocks.0.mlp.fc1.lora_B.weight")[1] == b"\2" * 28672 + b"\1" * 28672


def test_time_layers_are_left_out_of_the_other_form_of_the_model(tmp_path):
    tensors = {**h3_lora(), **pair("blocks.0.adaln_proj.linear", 96768, H3_TIME_WIDTH)}
    source = write(tmp_path / "a.safetensors", tensors)
    assert compare(read(source), H3).time_width == H3_TIME_WIDTH
    assert write_copy(source, tmp_path / "full.safetensors", H3.id, H3_TIME_WIDTH) == 2
    assert write_copy(source, tmp_path / "pruned.safetensors", H3.id, H3_PRUNED_TIME_WIDTH) == 1
    with pytest.raises(LoraError, match="completely"):
        write_copy(source, tmp_path / "turbo.safetensors", H3.id, H3_PRUNED_TIME_WIDTH, complete=True)


def test_one_layer_twice_is_refused(tmp_path):
    tensors = {**pair("blocks.0.mlp.fc2", 5376, 14336), **pair("transformer_blocks.0.ff.net.2", 5376, 14336)}
    with pytest.raises(LoraError, match="twice"):
        compare(read(write(tmp_path / "a.safetensors", tensors)), H3)


def test_ltx_layers_keep_their_numbers(tmp_path):
    copy = tmp_path / "copy.safetensors"
    write_copy(write(tmp_path / "a.safetensors", ltx_lora(fill=5)), copy, LTX.id)
    assert tensor(copy, "transformer_blocks.0.attn1.to_q.lora_B.weight") == ([4096, 1], b"\5" * 8192)
    assert lora_files.is_time_layer("blocks.0.adaln_proj.linear")


@pytest.mark.parametrize("name", [
    "diffusion_model.transformer_blocks.3.img_mlp.gate_up", "lora_unet_transformer_blocks_3_img_mlp_gate_up",
])
def test_two_qwen_layers_in_one_are_taken_apart(tmp_path, name):
    qwen = BASES["qwen-image-2.1"]
    layers = pair(name, 24576, 4096, rank=2, fill=1, alpha=1)
    half = 12288 * 2 * 2
    dtype, shape, _ = layers[f"{name}.lora_B.weight"]
    layers[f"{name}.lora_B.weight"] = (dtype, shape, b"\x05" * half + b"\x06" * half)
    source = write(tmp_path / "a.safetensors", layers)
    fit = compare(read(source), qwen)
    assert not fit.unfit
    copy = tmp_path / "copy.safetensors"
    assert write_copy(source, copy, qwen.id) == 2
    for layer, fill in (("gate_layer", 5), ("proj", 6)):
        layer = f"transformer_blocks.3.img_mlp.{layer}"
        assert tensor(copy, f"{layer}.lora_B.weight") == ([12288, 2], bytes([fill]) * half)
        assert tensor(copy, f"{layer}.lora_A.weight") == ([2, 4096], b"\x01" * (2 * 4096 * 2))
        assert struct.unpack("<f", tensor(copy, f"{layer}.alpha")[1])[0] == 1


def test_a_joined_qwen_layer_of_another_size_does_not_fit(tmp_path):
    name = "transformer_blocks.0.img_mlp.gate_up"
    for outputs in (12288, 24575):
        path = write(tmp_path / f"{outputs}.safetensors", pair(name, outputs, 4096))
        fit = compare(read(path), BASES["qwen-image-2.1"])
        assert not fit.layers and fit.unfit
