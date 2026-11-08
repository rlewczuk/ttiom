# SPDX-License-Identifier: Apache-2.0
"""The engine command line of a device run (built, never run) and the session's defaults."""

import json
import re

from ttiom.eval import cli, report
from ttiom.eval.runs import Session

from .conftest import ENGINE, ROOT


def test_device_command(tmp_path):
    args = cli.parser().parse_args(["quality", "--model-dir", "/m/d", "--set", "a=1", "--out", str(tmp_path)])
    argv = Session("quality", args).command([("k.v", 1)])
    assert argv[:6] == [str(ROOT / "scripts" / "device-run"), "--device", "--ram", "--timeout", "14400", "--"]
    assert argv[6:] == [
        str(ENGINE),
        "--model-dir",
        "/m/d",
        "--set",
        "a=1",
        "--set",
        "k.v=1",
        "--set",
        "placement.profile.shipped_only=true",
    ]


def test_out_default_under_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path))
    args = cli.parser().parse_args(["quality", "--fake", "--timeout", "60"])
    session = Session("quality", args)
    assert session.out.parent == tmp_path / "eval"
    assert re.fullmatch(r"\d{8}-\d{6}-quality", session.out.name)
    assert session.out.name.startswith(session.started.strftime("%Y%m%d-%H%M%S"))
    assert session.timeout_s == 60 and session.model_dir is None


def test_usage_errors():
    assert cli.main([]) == 2
    assert cli.main(["quality", "--set", "no-equals"]) == 2
    assert cli.main(["quality", "--timeout", "0"]) == 2


def test_write_json_leaves_no_tmp(tmp_path):
    report.write_text(tmp_path / "summary.json", json.dumps({"a": 1}))
    assert [p.name for p in tmp_path.iterdir()] == ["summary.json"]


def test_repro_and_speed_device_commands(tmp_path):
    prefix = [str(ROOT / "scripts" / "device-run"), "--device", "--ram", "--timeout", "3600", "--"]
    for kind, keys in (("speed", ()), ("repro", (("reproducible", True),))):
        args = cli.parser().parse_args([kind, "--model-dir", "/m/d", "--out", str(tmp_path)])
        argv = Session(kind, args).command(keys)
        assert argv[:6] == prefix, kind
        keys = ["--set", "reproducible=true"] if kind == "repro" else []
        assert argv[7:] == ["--model-dir", "/m/d", *keys, "--set", "placement.profile.shipped_only=true"], kind
