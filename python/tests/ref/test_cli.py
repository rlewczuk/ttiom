# SPDX-License-Identifier: Apache-2.0
"""ttiom-ref's subcommands on the small test checkpoint with the real tokenizer, run in-process.
Long (docs/TESTING_MANUAL.md § Which language). Default coverage: ref/test_calibration.py, ref/test_profile.py
(ttiom-ref's subcommands through cli.main)."""

import json
import math
import re
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from ttiom import paths
from ttiom.ref import Model, Rounding, cli, golden, ista, prompts, tokenizer
from ttiom.ref.testing import write_ista_gguf
from ttiom.ref.weights import CheckpointSource

from .conftest import CachedSource

pytestmark = [
    pytest.mark.long,
    pytest.mark.needs("TTIOM_CHECKPOINT_DIR"),
    pytest.mark.usefixtures("at_tools_checkpoint"),
]

SUMMARY = re.compile(r"^ttiom-ref: wall \d+\.\d s, peak RssAnon \d+\.\d\d GB$", re.M)


@pytest.fixture(scope="module")
def source(tools_checkpoint):
    return CachedSource(CheckpointSource(tools_checkpoint))


@pytest.fixture(autouse=True)
def cached_weights(monkeypatch, source, tools_checkpoint):
    """make_model reads the weights through the module's cache, which keeps the tests within their time budget."""

    def checkpoint_source(dir):
        assert Path(dir) == tools_checkpoint
        return source

    monkeypatch.setattr(cli, "CheckpointSource", checkpoint_source)


@pytest.fixture(scope="module")
def model(source):
    return Model(source)


@pytest.fixture(scope="module")
def tok():
    return tokenizer.load(paths.checkpoint_dir() / "tokenizer.json")


def _greedy(model, ids: list[int], n: int, stop: int | None = None) -> list[int]:
    """n new ids by hand: the argmax after a prefill, then decode steps fed with the last argmax."""
    out = [int(model.prefill(torch.tensor([ids]), logits="all")[0, -1].argmax())]
    while len(out) < n and out[-1] != stop:
        out.append(int(model.decode(torch.tensor([[out[-1]]]))[0, -1].argmax()))
    return out


def _main(capsys, *argv) -> tuple[int, str, str]:
    code = cli.main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def test_run_ids_decodes_greedily(capsys, tmp_path, model, tok):
    ids = [0, 523, 9081, 33, 1200, 77, 4096]
    expected = _greedy(model, ids, 3)
    # a list, or a dump's ids.json
    for form, n in [(ids, 2), ({"prompt": ids, "decode": []}, 0)]:
        f = tmp_path / "ids.json"
        f.write_text(json.dumps(form))
        code, out, err = _main(capsys, "run", "--ids", str(f), "--decode", str(n))
        assert code == 0
        decode = expected[: n + 1]
        assert json.loads(out) == {"prompt": ids, "decode": decode, "text": tok.decode(decode)}
        assert SUMMARY.search(err)


def test_run_text_and_chat_prompts(capsys):
    _, out, _ = _main(capsys, "run", "--text", "Hello world", "--decode", "0", "--layers", "1")
    got = json.loads(out)
    assert got["prompt"] == [0, *prompts.tokenize("Hello world")] and len(got["decode"]) == 1
    _, out, _ = _main(capsys, "run", "--chat", "Hi", "--decode", "0", "--layers", "1")
    assert json.loads(out)["prompt"] == prompts.chat("Hi")


@pytest.fixture(scope="module")
def ista_gguf(source, tmp_path_factory):
    """The tools checkpoint as an ISTA GGUF: every quantized weight stored as F32, which holds it exactly."""
    return write_ista_gguf(
        tmp_path_factory.mktemp("ista"), source, lambda name, stored: ista.Q.BF16 if stored == "BF16" else ista.Q.F32
    )


def test_run_source_ista_gives_the_ids_of_the_original(capsys, tmp_path, monkeypatch, ista_gguf):
    monkeypatch.setenv("TTIOM_ISTA_DIR", str(ista_gguf))
    f = tmp_path / "ids.json"
    f.write_text(json.dumps([0, 523, 9081, 33, 1200, 77, 4096]))

    outs = [_main(capsys, "run", "--ids", str(f), "--decode", "3", "--source", s)[1] for s in ("original", "ista")]

    assert json.loads(outs[0]) == json.loads(outs[1])


def test_make_model_takes_source_and_rounding(monkeypatch, ista_gguf):
    monkeypatch.setenv("TTIOM_ISTA_DIR", str(ista_gguf))
    for command in ("run --text a", "generate --chat a", "ppl f"):
        argv = command.split()
        default = cli.make_model(_parse([*argv]))
        assert default.rounding == Rounding.official() and default.source is not None
        assert not isinstance(default.source, ista.IstaSource)
        model = cli.make_model(_parse([*argv, "--source", "ista", "--rounding", "none"]))
        assert isinstance(model.source, ista.IstaSource) and model.source.dir == ista_gguf
        assert model.rounding == Rounding.none()


def test_rounding_none_changes_the_logits(capsys, source):
    ids = torch.tensor([[0, 523, 9081, 33, 1200, 77, 4096]])
    official = Model(source).prefill(ids)
    none = cli.make_model(_parse(["run", "--text", "a", "--rounding", "none"])).prefill(ids)

    assert torch.equal(none, Model(source, rounding=Rounding.none()).prefill(ids))
    assert not torch.equal(none, official)


def _parse(argv):
    parser = cli.argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    for name, command in cli.COMMANDS.items():
        command.add_arguments(sub.add_parser(name))
    return parser.parse_args(argv)


@pytest.mark.parametrize(
    "argv",
    [["run"], ["run", "--text", "a", "--chat", "b"], ["run", "--text", "a", "--decode", "-1"], ["nope"], []],
)
def test_usage_errors_return_2(capsys, argv):
    assert cli.main(argv) == 2


def test_a_bad_ids_file_fails_with_1(capsys, tmp_path):
    f = tmp_path / "ids.json"
    f.write_text('{"decode": [1]}')
    code, out, err = _main(capsys, "run", "--ids", str(f))
    assert code == 1 and out == "" and "ttiom-ref: error:" in err and SUMMARY.search(err)


def test_generate_prints_the_greedy_text(capsys, model, tok):
    code, out, err = _main(capsys, "generate", "--chat", "Hi there", "--max-new", "3")
    expected = _greedy(model, prompts.chat("Hi there"), 3, stop=1)
    assert code == 0 and out == tok.decode([t for t in expected if t != 1]) + "\n"
    assert SUMMARY.search(err)


class _StubModel:
    """Argmaxes a after the prefill, then 1 (EOS), then b."""

    def __init__(self, argmaxes):
        self.argmaxes, self.fed = list(argmaxes), []

    def _logits(self):
        logits = torch.zeros(1, 1, 300)
        logits[0, 0, self.argmaxes.pop(0)] = 1
        return logits

    def prefill(self, ids, logits):
        assert logits == 1
        return self._logits()

    def decode(self, ids):
        self.fed.append(int(ids))
        return self._logits()


def test_generate_stops_after_eos(capsys, monkeypatch, tok):
    stub = _StubModel([272, 1, 290])
    monkeypatch.setattr(cli, "make_model", lambda args: stub)
    code, out, _ = _main(capsys, "generate", "--chat", "x")
    assert code == 0 and out == tok.decode([272]) + "\n" and stub.fed == [272]


def _texts(tmp_path) -> list[str]:
    code = (paths.checkpoint_dir() / "encoding" / "encoding.py").read_text(encoding="utf-8")
    files = []
    for name, text in [("a.txt", code[:2000]), ("b.txt", "The quick brown fox jumps over the lazy dog. " * 30)]:
        (tmp_path / name).write_text(text, encoding="utf-8")
        files.append(str(tmp_path / name))
    return files


def test_ppl_is_exp_mean_nll_of_one_batch_prefill(capsys, tmp_path, model):
    files = _texts(tmp_path)
    code, out, err = _main(capsys, "ppl", *files, "--tokens", "64")
    assert code == 0 and SUMMARY.search(err)

    ids = torch.tensor([prompts.tokenize(open(f, encoding="utf-8").read())[:64] for f in files])
    logits = model.prefill(ids, logits="all").double()
    nll = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction="none")
    nll = nll.view(2, 63)
    expected = [(f, 63, math.exp(nll[i].mean())) for i, f in enumerate(files)] + [("all", 126, math.exp(nll.mean()))]

    lines = [line.split("\t") for line in out.splitlines()]
    assert [(name, int(n)) for name, n, _ in lines] == [(name, n) for name, n, _ in expected]
    for (_, _, printed), (_, _, ppl) in zip(lines, expected, strict=True):
        assert re.fullmatch(r"\d+\.\d{4}", printed)
        # printed as %.4f: equal to the reference rounded the same way
        assert float(printed) == pytest.approx(float(f"{ppl:.4f}"), rel=1e-9)


def test_ppl_of_a_short_file_fails_naming_it(capsys, tmp_path, monkeypatch):
    files = _texts(tmp_path)
    short = tmp_path / "short.txt"
    short.write_text("only a few words")
    monkeypatch.setattr(cli, "make_model", lambda args: pytest.fail("built a model for a short file"))
    code, out, err = _main(capsys, "ppl", files[0], str(short), "--tokens", "64")
    assert code == 1 and out == "" and str(short) in err and SUMMARY.search(err)


@pytest.mark.needs("TTIOM_DATA_DIR")
def test_golden_compare_runs_a_small_set_on_its_own_checkpoint(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "CheckpointSource", CheckpointSource)
    out = tmp_path / "r" / "free.json"

    code, stdout, stderr = _main(
        capsys, "golden-compare", "--prompt", "small/noengram/r0", "--mode", "free", "--decode", "1", "--json", str(out)
    )

    assert code == 0, stderr
    report = json.loads(out.read_text())
    assert report["run"]["prompt"] == "small/noengram/r0" and report["run"]["mode"] == "free"
    assert report["summary"]["positions"] == 301
    assert "small/noengram/r0 free: 301 positions, mean KL" in stdout and "reported only" in stdout
    assert SUMMARY.search(stderr)


@pytest.mark.needs("TTIOM_DATA_DIR")
def test_golden_compare_exits_1_and_names_the_first_failure(capsys, monkeypatch):
    monkeypatch.setattr(cli, "CheckpointSource", CheckpointSource)
    monkeypatch.setitem(golden.BOUNDS, ("small", "free"), golden.Bound(rel_l2=0.0))

    code, stdout, _ = _main(
        capsys, "golden-compare", "--prompt", "small/noengram/r0", "--mode", "free", "--decode", "0"
    )

    assert code == 1
    assert re.search(r"^FAIL: \d+ over the bounds; first: prefill step None layer 0 \S+ rel_l2", stdout, re.M), stdout
