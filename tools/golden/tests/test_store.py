# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys

import pytest
import torch

from ttiom_golden import store

from ttiom.ref import golden  # isort: skip  (python/src: ttiom_golden puts it on sys.path)


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path))
    return tmp_path / "refdata"


def _case(seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    tensors = {
        "a": torch.randint(0, 0x7F, (4, 64), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn),
        "a_s": torch.randint(120, 130, (4, 2), generator=gen, dtype=torch.uint8).view(torch.float8_e8m0fnu),
        "b": torch.randint(0, 256, (8, 32), generator=gen, dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        "c": torch.randn(4, 8, generator=gen).bfloat16(),
        "idx": torch.arange(6, dtype=torch.int32),
    }
    metadata = {"set": "demo", "case": f"c{seed}", "kernel": "fp8_gemm", "args": json.dumps({"block_size": 32})}
    return tensors, metadata


def _write_demo(rel_dir="kernels/demo", seeds=(0, 1), **kwargs):
    files = {f"c{s}": _case(s) for s in seeds}
    store.write_set(rel_dir, files, {"cases": list(files)}, **kwargs)
    return files


def _modes(path):
    return stat.S_IMODE(path.stat().st_mode)


def test_written_set_reads_back_with_its_dtypes_bits_and_metadata(root):
    files = _write_demo()

    for name, (tensors, metadata) in files.items():
        got, meta = golden.read(root / "kernels" / "demo" / f"{name}.safetensors")
        assert set(got) == set(tensors)
        for key, t in tensors.items():
            assert got[key].dtype == t.dtype
            assert torch.equal(got[key].view(torch.uint8), t.view(torch.uint8))
        assert meta["source"] == "golden"
        assert {k: meta[k] for k in metadata} == metadata
        assert meta["dtype.a_s"] == "float8_e8m0fnu" and meta["dtype.b"] == "float4_e2m1fn_x2"
        assert "dtype.c" not in meta
    assert golden.manifest("kernels/demo") == {"cases": ["c0", "c1"]}


def test_written_set_is_read_only_and_leaves_no_tmp(root):
    _write_demo()

    set_dir = root / "kernels" / "demo"
    assert _modes(set_dir) == 0o555
    assert {_modes(p) for p in set_dir.iterdir()} == {0o444}
    assert not (root / "kernels" / "demo.tmp").exists()


def test_sha256sums_lists_every_file_sorted_in_sha256sum_format(root):
    _write_demo("kernels/b")
    _write_demo("kernels/a", seeds=(2,))

    lines = (root / "SHA256SUMS").read_text().splitlines()
    names = [line.split("  ", 1)[1] for line in lines]
    assert names == [
        "kernels/a/c2.safetensors",
        "kernels/a/manifest.json",
        "kernels/b/c0.safetensors",
        "kernels/b/c1.safetensors",
        "kernels/b/manifest.json",
    ]
    for line in lines:
        digest, name = line.split("  ", 1)
        assert digest == hashlib.sha256((root / name).read_bytes()).hexdigest()
    if shutil.which("sha256sum"):
        subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=root, check=True)


def test_verify_passes_on_written_sets_and_readme(root):
    _write_demo()
    store.write_readme("# refdata\n")
    store.write_readme("# refdata, again\n")

    store.verify()
    assert (root / "README.md").read_text() == "# refdata, again\n"
    assert sum("README.md" in line for line in (root / "SHA256SUMS").read_text().splitlines()) == 1


def test_an_existing_set_is_kept_unless_forced(root):
    _write_demo()

    with pytest.raises(FileExistsError):
        _write_demo(seeds=(5,))
    _write_demo(seeds=(5,), force=True)

    set_dir = root / "kernels" / "demo"
    assert sorted(p.name for p in set_dir.iterdir()) == ["c5.safetensors", "manifest.json"]
    assert "c0.safetensors" not in (root / "SHA256SUMS").read_text()
    store.verify()


def test_a_leftover_tmp_from_a_crash_is_replaced(root):
    (root / "kernels" / "demo.tmp").mkdir(parents=True)
    (root / "kernels" / "demo.tmp" / "half.safetensors").write_bytes(b"x")

    _write_demo()

    assert not (root / "kernels" / "demo.tmp").exists()
    store.verify()


def test_verify_names_the_file_with_a_flipped_byte_in_a_copy(root, tmp_path):
    _write_demo()
    copy = tmp_path / "copy"
    shutil.copytree(root, copy)
    target = copy / "kernels" / "demo" / "c1.safetensors"
    os.chmod(target, 0o644)
    data = bytearray(target.read_bytes())
    data[len(data) // 2] ^= 0x01
    target.write_bytes(bytes(data))
    os.chmod(target, 0o444)

    with pytest.raises(store.IntegrityError, match="kernels/demo/c1.safetensors"):
        store.verify(copy)


def test_verify_fails_on_an_unlisted_file(root):
    _write_demo()
    (root / "kernels" / "stray.safetensors").write_bytes(b"x")

    with pytest.raises(store.IntegrityError, match="kernels/stray.safetensors"):
        store.verify()


def test_verify_fails_on_a_missing_file(root):
    _write_demo()
    set_dir = root / "kernels" / "demo"
    os.chmod(set_dir, 0o755)
    (set_dir / "c0.safetensors").unlink()

    with pytest.raises(store.IntegrityError, match="kernels/demo/c0.safetensors"):
        store.verify()


def test_verify_fails_on_a_writable_set_file(root):
    _write_demo()
    os.chmod(root / "kernels" / "demo" / "manifest.json", 0o644)

    with pytest.raises(store.IntegrityError, match="kernels/demo/manifest.json"):
        store.verify()


def test_commit_marks_a_dirty_tree(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "f").write_text("1")
    git("add", "f")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x")
    head = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout

    assert store.commit(tmp_path) == head.strip()
    (tmp_path / "f").write_text("2")
    assert store.commit(tmp_path) == head.strip() + "-dirty"


def test_the_capture_sources_are_tools_golden_and_python_src_ttiom(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    files = [tmp_path / "tools/golden/a.py", tmp_path / "python/src/ttiom/ref/b.py", tmp_path / "docs/c.md"]
    for f in files:
        f.parent.mkdir(parents=True)
        f.write_text("1")
    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x")

    assert not store.golden_tree_dirty(tmp_path)
    files[2].write_text("2")
    assert not store.golden_tree_dirty(tmp_path)
    files[1].write_text("2")
    assert store.golden_tree_dirty(tmp_path)
    git("checkout", "--", ".")
    (tmp_path / "tools/golden/new.py").write_text("")
    assert store.golden_tree_dirty(tmp_path)


def test_a_written_file_reads_back_read_only_and_verifies(root):
    store.write_file("model/prompts.json", b'{"a": 1}\n')

    assert store.read_file("model/prompts.json") == b'{"a": 1}\n'
    assert _modes(root / "model" / "prompts.json") == 0o444
    assert _modes(root / "model") & 0o200  # GOLDEN-MODEL adds sets next to it
    assert not (root / "model" / "prompts.json.tmp").exists()
    store.verify()


def test_an_existing_file_is_kept_unless_forced(root):
    store.write_file("model/prompts.json", b"one\n")

    with pytest.raises(FileExistsError):
        store.write_file("model/prompts.json", b"two\n")
    assert store.read_file("model/prompts.json") == b"one\n"

    store.write_file("model/prompts.json", b"two\n", force=True)
    assert store.read_file("model/prompts.json") == b"two\n"
    lines = [line for line in (root / "SHA256SUMS").read_text().splitlines() if "prompts.json" in line]
    assert lines == [f"{hashlib.sha256(b'two\n').hexdigest()}  model/prompts.json"]
    store.verify()


def test_read_file_refuses_a_changed_or_unlisted_file(root):
    store.write_file("model/prompts.json", b"one\n")
    target = root / "model" / "prompts.json"
    os.chmod(target, 0o644)
    target.write_bytes(b"onf\n")

    with pytest.raises(store.IntegrityError, match="model/prompts.json"):
        store.read_file("model/prompts.json")
    (root / "model" / "other.json").write_bytes(b"x")
    with pytest.raises(store.IntegrityError, match="model/other.json"):
        store.read_file("model/other.json")


def test_a_set_writer_writes_nested_files_read_only_with_sums(root):
    writer = store.SetWriter("model/real/p", root=root)
    tensors, metadata = _case(0)
    writer.add("prefill/L00.safetensors", tensors, metadata)
    writer.add("decode/00/top.safetensors", *_case(1))
    writer.add_json("ids.json", {"prompt": [1, 2], "decode": [3]})
    assert not (root / "model" / "real" / "p").exists()  # nothing final before finish
    writer.finish({"prompt": "p"})

    set_dir = root / "model" / "real" / "p"
    got, meta = golden.read(set_dir / "prefill" / "L00.safetensors")
    assert torch.equal(got["b"].view(torch.uint8), tensors["b"].view(torch.uint8)) and meta["source"] == "golden"
    assert json.loads((set_dir / "ids.json").read_text()) == {"prompt": [1, 2], "decode": [3]}
    assert golden.manifest("model/real/p") == {"prompt": "p"}
    for p in [set_dir, *set_dir.rglob("*")]:
        assert _modes(p) == (0o555 if p.is_dir() else 0o444), p
    names = [line.split("  ", 1)[1] for line in (root / "SHA256SUMS").read_text().splitlines()]
    assert names == [
        "model/real/p/decode/00/top.safetensors",
        "model/real/p/ids.json",
        "model/real/p/manifest.json",
        "model/real/p/prefill/L00.safetensors",
    ]
    assert not (root / "model" / "real" / "p.tmp").exists()
    assert store.verify() == 4


def test_a_set_writer_refuses_an_existing_set_unless_forced_and_keeps_it_until_finish(root):
    first = store.SetWriter("model/real/p", root=root)
    first.add_json("a.json", 1)
    first.finish({})

    with pytest.raises(FileExistsError):
        store.SetWriter("model/real/p", root=root)
    second = store.SetWriter("model/real/p", force=True, root=root)
    second.add_json("b.json", 2)
    assert (root / "model" / "real" / "p" / "a.json").exists()
    second.finish({})

    assert sorted(p.name for p in (root / "model" / "real" / "p").iterdir()) == ["b.json", "manifest.json"]
    assert "a.json" not in (root / "SHA256SUMS").read_text()
    store.verify()


def test_a_set_writer_replaces_a_leftover_tmp_and_abort_removes_its_own(root):
    leftover = root / "model" / "real" / "p.tmp" / "prefill"
    leftover.mkdir(parents=True)
    (leftover / "half.safetensors").write_bytes(b"x")
    os.chmod(leftover, 0o555)

    writer = store.SetWriter("model/real/p", root=root)
    assert not leftover.exists()
    writer.add("prefill/L00.safetensors", *_case(0))
    writer.abort()

    assert not (root / "model" / "real" / "p.tmp").exists() and not (root / "model" / "real" / "p").exists()


def test_write_set_still_writes_flat_sets_through_the_set_writer(root):
    _write_demo("kernels/demo")

    assert sorted(p.name for p in (root / "kernels" / "demo").iterdir()) == [
        "c0.safetensors",
        "c1.safetensors",
        "manifest.json",
    ]
    store.verify()


def test_verify_catches_a_writable_nested_file(root):
    writer = store.SetWriter("model/real/p", root=root)
    writer.add("prefill/L00.safetensors", *_case(0))
    writer.finish({})
    os.chmod(root / "model" / "real" / "p" / "prefill", 0o755)

    with pytest.raises(store.IntegrityError, match="model/real/p/prefill: writable"):
        store.verify()


def test_importing_from_another_tree_than_ttiom_golden_tree_raises(tmp_path):
    src = str(store.REPO / "tools" / "golden" / "src")
    code = f"import sys; sys.path.insert(0, {src!r}); import ttiom_golden; print(ttiom_golden.REPO)"
    env = {k: v for k, v in os.environ.items() if k != "TTIOM_GOLDEN_TREE"}

    ok = subprocess.run(
        [sys.executable, "-I", "-c", code],
        env=env | {"TTIOM_GOLDEN_TREE": str(store.REPO)},
        capture_output=True,
        text=True,
    )
    bad = subprocess.run(
        [sys.executable, "-I", "-c", code],
        env=env | {"TTIOM_GOLDEN_TREE": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    unset = subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True)

    assert ok.returncode == 0 and ok.stdout.strip() == str(store.REPO), ok.stderr
    assert bad.returncode != 0 and f"TTIOM_GOLDEN_TREE={tmp_path}" in bad.stderr
    assert unset.returncode == 0, unset.stderr
