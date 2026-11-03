# SPDX-License-Identifier: Apache-2.0
"""check: a Calibration Set against its calibration.json, the span rules and the Teacher texts."""

import dataclasses
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from ttiom.quality.ids import TEXTS_DIR
from ttiom.ref.calibration import reader, sources
from ttiom.ref.calibration.overlap import Grams, teacher_grams, teacher_texts
from ttiom.ref.calibration.render import Renderer
from ttiom.ref.tokenizer import Tokenizer

_HEX40 = re.compile(r"[0-9a-f]{40}")


def set_problems(cal: dict) -> list[str]:
    """What breaks the limits of calibration.json: the licences, pins and URLs of the datasets, the total, the
    category shares and the Wikipedia languages."""
    out, lim = [], cal["limits"]
    for key, ds in cal["datasets"].items():
        bad = sorted(set(ds["license"]) - sources.ALLOWED_LICENSES)
        if not ds["license"] or bad:
            out.append(f"dataset {key}: license {ds['license']} is not in the allowed set")
        if not _HEX40.fullmatch(ds["revision"]):
            out.append(f"dataset {key}: revision {ds['revision']!r} is not 40 hex digits")
        if ds["url"] != f"{sources.HUB}/{ds['repo']}":
            out.append(f"dataset {key}: url {ds['url']!r} is not {sources.HUB}/{ds['repo']}")
    lo, hi = lim["total_tokens"]
    if not lo <= cal["tokens"] <= hi:
        out.append(f"{cal['tokens']} tokens in all, outside {lo}-{hi}")
    tol = lim["share_tolerance"]
    for c, v in cal["categories"].items():
        if abs(v["share"] - v["target_share"]) > tol:
            out.append(f"category {c}: share {v['share']:.4f}, outside {v['target_share']:.4f} ± {tol}")
    langs = cal["languages"]
    multilingual = sum(langs.values())
    if len(langs) < lim["min_languages"]:
        out.append(f"{len(langs)} Wikipedia languages, fewer than {lim['min_languages']}")
    out += [f"no {lang} documents" for lang in lim.get("required_languages", []) if lang not in langs]
    lo, hi = lim["language_share"]
    for lang, tokens in langs.items():
        if not lo <= tokens / multilingual <= hi:
            out.append(f"language {lang}: {tokens / multilingual:.4f} of the multilingual tokens, outside {lo}-{hi}")
    return out


@dataclasses.dataclass(frozen=True)
class Findings:
    problems: list[str]  # every violation; empty when the set passes
    shared: int  # distinct token 13-grams shared with the Teacher texts
    dropped: int  # calibration.json's overlap.dropped


def _documents(cal: dict, docs: list[reader.Document], renderer: Renderer) -> list[str]:
    out, lim = [], cal["limits"]
    long_lo, long_hi = lim["long_tokens"]
    for d in docs:
        where = f"document {d.index} ({d.dataset} {d.row})"
        if d.ids[0] != renderer.bos:
            out.append(f"{where}: starts with id {d.ids[0]}, not BOS")
        lo, hi = (long_lo, long_hi) if d.category == "long" else (1, lim["max_tokens"])
        if not lo <= d.tokens <= hi:
            out.append(f"{where}: {d.tokens} tokens, outside {lo}-{hi}")
        if cal["datasets"].get(d.dataset, {}).get("category") != d.category:
            out.append(f"{where}: category {d.category} is not its dataset's")
        out += [f"{where}: {v}" for v in renderer.violations(d.category, d.ids, list(d.decode))]
    return out


def _recount(cal: dict, docs: list[reader.Document]) -> tuple[dict, list[str]]:
    """cal with its counts recomputed from the documents, and where calibration.json disagrees with them."""
    out, tokens, counts, languages = [], Counter(), Counter(), Counter()
    language = {(k, f["path"]): f.get("language") for k, ds in cal["datasets"].items() for f in ds["files"]}
    for d in docs:
        tokens[d.dataset] += d.tokens
        counts[d.dataset] += 1
        if lang := language.get((d.dataset, d.row.rsplit(":", 1)[0])):
            languages[lang] += d.tokens
    for key, ds in cal["datasets"].items():
        if (ds["documents"], ds["tokens"]) != (counts[key], tokens[key]):
            out.append(f"dataset {key}: calibration.json says {ds['documents']} documents of {ds['tokens']} tokens")
    total = sum(d.tokens for d in docs)
    if cal["tokens"] != total:
        out.append(f"calibration.json says {cal['tokens']} tokens, the documents have {total}")
    by_cat = Counter()
    for d in docs:
        by_cat[d.category] += d.tokens
    recount = dict(cal, tokens=total, languages=dict(languages))
    recount["categories"] = {
        c: dict(v, tokens=by_cat[c], share=by_cat[c] / total if total else 0) for c, v in cal["categories"].items()
    }
    return recount, out


def check(dir: Path | str | None = None, teacher_dir: Path = TEXTS_DIR, tokenizer: Tokenizer | None = None) -> Findings:
    """The findings of the set in dir (default $TTIOM_DATA_DIR/calibration) against calibration.json, the length
    bounds, the span rules, the totals and shares, and the Teacher texts. tokenizer defaults to the checkpoint's."""
    dir = Path(dir) if dir is not None else reader.default_dir()
    if tokenizer is None:
        from ttiom.ref import prompts

        tokenizer = prompts._tokenizer()
    cal = json.loads((dir / "calibration.json").read_text())
    renderer = Renderer(tokenizer, None)
    out = []
    ids_sha = hashlib.sha256((dir / "ids.u32").read_bytes()).hexdigest()
    if ids_sha != cal["ids_sha256"]:
        out.append(f"ids.u32 has sha256 {ids_sha}, calibration.json says {cal['ids_sha256']}")
    tok_sha = reader.sha256_file(tokenizer.path)
    if tok_sha != cal["tokenizer_sha256"]:
        out.append(f"{tokenizer.path} has sha256 {tok_sha}, the set was made with {cal['tokenizer_sha256']}")
    teacher = {f.name: reader.sha256_file(f) for f in teacher_texts(teacher_dir)}
    if teacher != {t["file"]: t["sha256"] for t in cal["overlap"]["teacher"]}:
        out.append(f"the Teacher texts in {teacher_dir} differ from those of calibration.json")
    try:
        docs = reader.load(dir)
    except ValueError as e:
        return Findings([*out, str(e)], 0, cal["overlap"]["dropped"])
    out += _documents(cal, docs, renderer)
    recount, disagree = _recount(cal, docs)
    out += disagree + set_problems(recount)
    grams: Grams = teacher_grams(teacher_dir, renderer)
    shared = set().union(*(grams.shared(d.ids) for d in docs)) if docs else set()
    if shared:
        out.append(f"{len(shared)} token 13-grams shared with the Teacher texts")
    return Findings(out, len(shared), cal["overlap"]["dropped"])
