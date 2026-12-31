import json
import shutil
from types import SimpleNamespace

import httpx
import pytest
from lora_data import h3_lora, ltx_lora, pair, write

from remix_runner import cli, lora_commands
from remix_runner import loras as loras_module
from remix_runner.civitai import Civitai
from remix_runner.errors import InvalidRequest, ModelNotReady, RunnerError
from remix_runner.lora_files import H3_TIME_WIDTH, LoraError
from remix_runner.loras import Loras, plain_name
from remix_runner.models import find_version

LTX = find_version("ltx-2.5-video@int4")[1]
MAC, FULL, PRUNED = (find_version(f"minimax-h3-video@{name}")[1] for name in ("int4", "int8-full-cuda", "int8-cuda"))
FLASH = find_version("minimax-h3-video@flash-int8")[1]


@pytest.fixture
def loras(store):
    return Loras(store)


@pytest.fixture
def add(loras, tmp_path, cancel):
    def add(tensors=None, name="My Style", bases=("ltx-2.5",), **options):
        file = write(tmp_path / "source.safetensors", tensors or ltx_lora())
        copy, sha256 = loras.copy_in(file, cancel)
        return loras.add(copy, sha256, name, list(bases), **options)
    return add


def test_a_lora_is_kept_and_offered_where_it_fits(loras, add):
    lora = add(strength=0.8, trigger="neon")
    assert lora.slug == "my-style" and loras.all() == [lora] and loras.find("MY STYLE") == lora
    offer = loras.offer(LTX)
    assert (offer.max, len(offer.items)) == (4, 1)
    assert (offer.items[0].key, offer.items[0].strength, offer.items[0].trigger) == (lora.sha256, 0.8, "neon")
    assert loras.offer(MAC).items == [] and loras.offer(FLASH) is None
    assert not list((loras.root / ".downloads").iterdir())


def test_same_names_stay_apart_and_the_same_file_is_one_lora(loras, add):
    first, second = add(), add(ltx_lora(fill=1))
    assert (first.slug, second.slug) == ("my-style", "my-style-2")
    with pytest.raises(LoraError, match="my-style, my-style-2"):
        loras.find("My Style")
    again = add(name="Other", strength=0.5)
    assert (again.slug, again.name, again.strength, len(loras.all())) == ("my-style", "Other", 0.5, 2)


def test_one_file_can_be_for_both_h3_models(loras, add):
    add(h3_lora(), bases=["minimax-h3-ref2va"])
    assert add(h3_lora(), bases=["minimax-h3-fl2va"]).bases == ["minimax-h3-fl2va", "minimax-h3-ref2va"]


def test_a_lora_that_does_not_fit_is_refused(loras, add):
    with pytest.raises(LoraError, match="none of its layers fit"):
        add(bases=["minimax-h3-ref2va"])
    mixed = {**ltx_lora(), **pair("unknown.layer", 8, 8)}
    with pytest.raises(LoraError, match="1 layers.*unknown.layer.*--allow-partial"):
        add(mixed)
    assert loras.all() == []
    assert add(mixed, allow_partial=True).partial and loras.offer(LTX).items[0].partial


def test_time_layers_make_it_partial_on_a_pruned_model_only(loras, add):
    time = pair("blocks.0.adaln_proj.linear", 96768, H3_TIME_WIDTH)
    add({**h3_lora(), **time}, bases=["minimax-h3-ref2va"])
    assert not loras.offer(FULL).items[0].partial and loras.offer(PRUNED).items[0].partial
    loras.remove(loras.all()[0])
    add(time, bases=["minimax-h3-ref2va"])
    assert loras.offer(FULL).items and not loras.offer(PRUNED).items


def test_a_job_holds_its_loras(loras, add):
    lora = add()
    with loras.in_use(LTX, [(lora.sha256, 0.5)]) as uses:
        assert (uses[0].path, uses[0].strength) == (loras.path(lora), 0.5)
        with pytest.raises(LoraError, match="A job is using"):
            loras.remove(lora)
    loras.remove(lora)
    assert not loras.all()


def test_a_job_cannot_use_a_missing_changed_or_unfit_lora(loras, add):
    lora = add()
    for version, key, error in ((LTX, "0" * 64, ModelNotReady), (MAC, lora.sha256, LoraError)):
        with pytest.raises(error), loras.in_use(version, [(key, 1)]):
            pass
    with loras.path(lora).open("ab") as out:
        out.write(b"x")
    assert loras.offer(LTX).items == []
    with pytest.raises(ModelNotReady, match="has changed"), loras.in_use(LTX, [(lora.sha256, 1)]):
        pass


def test_a_full_disk_is_noticed_before_copying(loras, add, monkeypatch):
    monkeypatch.setattr(loras_module.shutil, "disk_usage", lambda path: SimpleNamespace(free=1000))
    with pytest.raises(LoraError, match="Not enough disk space"):
        add()


def test_names_are_ones_that_remix_studio_accepts():
    assert plain_name(" a<b>\x00c\n d ") == "a b c d"
    assert plain_name("<>") == "LoRA" and len(plain_name("x" * 500)) == 200


def test_a_damaged_info_file_hides_only_its_own_lora(loras, add):
    lora = add()
    shutil.copytree(loras.root / lora.slug, loras.root / "broken")
    (loras.root / "broken" / "info.json").write_text("{")
    assert loras.all() == [lora]


# The commands


VERSION = {"id": 20, "modelId": 10, "name": "v1", "baseModel": "LTXV 2.5", "trainedWords": ["neon"],
           "air": "urn:air:ltxv25:lora:civitai:10@20", "model": {"name": "Neon", "type": "LORA"},
           "files": [{"id": 1, "name": "neon.safetensors", "type": "Model", "sizeKB": 1,
                      "hashes": {"SHA256": "A" * 64}}]}


class Site:
    """Civitai's answers by path. Anything else is a 404."""

    def __init__(self):
        self.answers = {"/api/v1/model-versions/20": VERSION}
        self.asked = []

    def __call__(self, request):
        self.asked.append(request)
        found = self.answers.get(request.url.path)
        return httpx.Response(200, json=found) if found else httpx.Response(404, json={})


@pytest.fixture
def run(store, cancel, monkeypatch):
    """Run a command line. `answers` are typed one after another; without any, nobody is there."""
    site = Site()
    monkeypatch.setattr(lora_commands.credentials, "civitai_token", lambda: None)
    monkeypatch.setattr(lora_commands, "Civitai", lambda token, cancel, say: Civitai(
        token, cancel, say, httpx.Client(transport=httpx.MockTransport(site)), retry_seconds=0))

    def run(*line, answers=()):
        left = list(answers)
        monkeypatch.setattr(lora_commands, "_can_ask", lambda: bool(answers))
        monkeypatch.setattr("builtins.input", lambda question: left.pop(0))
        args = cli.build_parser().parse_args(list(line))
        args.run(args, None, store, cancel)
        assert not left, "a question was not asked"

    run.site = site
    return run


@pytest.fixture
def file(tmp_path):
    return str(write(tmp_path / "neon.safetensors", ltx_lora()))


def test_the_main_model_is_used_if_given_and_asked_for_if_not(run, loras, file):
    run("loras", "add", file, "--for", "ltx-2.5")
    assert loras.all()[0].bases == ["ltx-2.5"]
    loras.remove(loras.all()[0])
    run("loras", "add", file, answers=["9", "3"])
    assert loras.all()[0].bases == ["ltx-2.5"]


def test_without_an_answer_nothing_is_added(run, loras, file):
    with pytest.raises(RunnerError, match="--for"):
        run("loras", "add", file, "--yes")
    assert loras.all() == [] and not list((loras.root / ".downloads").iterdir())


def test_a_file_is_looked_up_by_its_hash_only(run, loras, file, tmp_path, cancel):
    copy, sha256 = loras.copy_in(tmp_path / "neon.safetensors", cancel)
    copy.unlink()
    run.site.answers[f"/api/v1/model-versions/by-hash/{sha256}"] = VERSION
    run("loras", "add", file, answers=[""])  # Return takes what Civitai's label suggests.
    [lora] = loras.all()
    assert (lora.name, lora.trigger, lora.bases) == ("Neon (v1)", "neon", ["ltx-2.5"])
    assert lora.source == "https://civitai.com/models/10?modelVersionId=20"
    assert [request.content for request in run.site.asked] == [b""]
    run.site.asked.clear()
    run("loras", "add", file, "--for", "ltx-2.5", "--no-lookup")
    assert not run.site.asked


def test_a_download_needs_a_token(run):
    with pytest.raises(RunnerError, match="civitai login"):
        run("loras", "add", "https://civitai.com/models/10?modelVersionId=20", "--for", "ltx-2.5", "--yes")


@pytest.mark.parametrize("changes, message", [
    ({"baseModel": "LTXV2"}, "which no model here uses"),
    ({"model": {"name": "Neon", "type": "DoRA"}}, "Only LoRAs"),
    ({"files": [{**VERSION["files"][0], "name": "neon.zip"}]}, "no .safetensors"),
    ({"files": [VERSION["files"][0], {**VERSION["files"][0], "id": 2}]}, "several files"),
])
def test_what_cannot_be_added_is_refused_before_a_download(run, changes, message):
    run.site.answers["/api/v1/model-versions/20"] = {**VERSION, **changes}
    bases = [] if "baseModel" in changes else ["--for", "ltx-2.5"]
    with pytest.raises(RunnerError, match=message):
        run("loras", "add", "civitai:10@20", *bases, "--yes")


def test_a_link_without_a_version_asks_unless_one_is_left(run):
    versions = [{**VERSION, "id": number, "baseModel": label} for number, label in
                ((20, "LTXV 2.5"), (21, "MiniMax H3"), (22, "MiniMax H3"))]
    run.site.answers["/api/v1/models/10"] = {"id": 10, "name": "Neon", "type": "LORA", "modelVersions": versions}
    link = "https://civitai.com/models/10/neon"
    # One version is for LTX, so this gets as far as the token.
    with pytest.raises(RunnerError, match="token"):
        run("loras", "add", link, "--for", "ltx-2.5", "--yes")
    for bases in ([], ["--for", "minimax-h3-ref2va"]):
        with pytest.raises(RunnerError, match="several versions"):
            run("loras", "add", link, *bases, "--yes")


def test_run_local_picks_loras_with_their_strength(store, add):
    first, second = add(strength=0.7), add(ltx_lora(fill=1), name="Second")

    def wanted(*names, strengths=()):
        return cli._wanted_loras(SimpleNamespace(lora=list(names), lora_strength=list(strengths)), store)

    assert wanted("my-style", "second", strengths=[0.3]) == [(first.sha256, 0.3), (second.sha256, 1.0)]
    assert wanted("my-style") == [(first.sha256, 0.7)]
    for names, strengths in ((["second"] * 2, []), (["second"], [1, 1]), (["second"] * 5, [])):
        with pytest.raises(InvalidRequest):
            wanted(*names, strengths=strengths)


def test_info_never_holds_the_folder_name(loras, add):
    assert "slug" not in json.loads((loras.root / add().slug / "info.json").read_text())
