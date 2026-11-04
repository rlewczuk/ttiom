# SPDX-License-Identifier: Apache-2.0
"""Writes the C++ tokenizer's expected values, test/data/tokenizer/cases.jsonl, from HF `tokenizers`.

    uv run --project python python test/tokenizer/gen_cases.py [--out PATH] [--check [--full]]

Reads $TTIOM_CHECKPOINT_DIR/tokenizer.json and the chat-format examples beside it, the corpus in
test/data/tokenizer/corpus/ and the Teacher texts in data/teacher/. The output is deterministic (fixed seed).

--check regenerates every line but the sweep in memory and exits 1 unless the committed file is identical; of
the committed sweep it checks the form, the tiling and the lengths at a sample (Generator.check_sweep), since
the full sweep takes ~10 s. The sweep depends only on the tokenizers version and tokenizer.json, which the meta
line pins, on PROBES and on the sweep code: after an edit of PROBES or the sweep code, run --check --full, which
regenerates the sweep too (ctest tokenizer_cases_full). Writing always runs the full sweep.

Lines, compact JSON:
- first: {"meta": {"tokenizers", "seed", "tokenizer_json_sha256"}};
- encode cases: {"name", "text", "ids", "pieces", "decoded"}: `ids` from encode(text, add_special_tokens=False),
  `pieces` the UTF-8 byte lengths of pre_tokenize_str(text)'s consecutive pieces, `decoded` from
  decode(ids, skip_special_tokens=False);
- decode-only cases: {"name", "ids", "decoded"};
- last: {"sweep": {"probes", "ranges"}}: each probe [prefix, suffix, copies] stands for
  prefix + c * copies + suffix; each range [first, last, lengths] holds, per probe, the piece lengths in
  codepoints shared by every Unicode scalar value c in first..last.

Corpus files whose name ends in .jsonl hold one case per line, as a JSON string; any other file is one case.
Every content minimum of the Acceptance Criteria is asserted here.
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
import unicodedata
from pathlib import Path

import tokenizers
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "test" / "data" / "tokenizer"
CORPUS = DATA / "corpus"
TEACHER = ROOT / "data" / "teacher"
TEACHER_TEXTS = ["agent", "code", "docs", "english", "multilingual"]
SEED = 20261103
MAX_BYTES = 5_000_000  # cases.jsonl plus the corpus
RUN = 65536
FUZZ_CASES = 6000
DECODE_CASES = 2400
PROBES = [["a", "a", 1], [" ", "!", 1], ["1", "\n", 1], ["", "", 2]]
SWEEP_STRIDE = 64  # check_sweep's sample: every range's ends and every 64th codepoint

CODE_LANGUAGES = {
    ".cpp": "C++",
    ".py": "Python",
    ".sh": "Bash",
    ".cmake": "CMake",
    ".toml": "TOML",
    ".json": "JSON",
    ".go": "Go",
    ".rs": "Rust",
    ".js": "JavaScript",
    "Makefile": "Make",
}

# Scripts counted in the multilingual corpus, by codepoint ranges.
SCRIPTS = {
    "Han": [(0x4E00, 0x9FFF)],
    "Hiragana": [(0x3040, 0x309F)],
    "Katakana": [(0x30A0, 0x30FF)],
    "Half-width katakana": [(0xFF66, 0xFF9F)],
    "Hangul": [(0xAC00, 0xD7A3)],
    "Arabic": [(0x0600, 0x06FF)],
    "Hebrew": [(0x0590, 0x05FF)],
    "Devanagari": [(0x0900, 0x097F)],
    "Thai": [(0x0E00, 0x0E7F)],
    "Cyrillic": [(0x0400, 0x04FF)],
    "Greek": [(0x0370, 0x03FF)],
    "Latin": [(0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F), (0x1E00, 0x1EFF)],
    "Armenian": [(0x0530, 0x058F)],
    "Georgian": [(0x10A0, 0x10FF)],
    "Bengali": [(0x0980, 0x09FF)],
    "Tamil": [(0x0B80, 0x0BFF)],
    "Ethiopic": [(0x1200, 0x137F)],
    "Telugu": [(0x0C00, 0x0C7F)],
    "Gujarati": [(0x0A80, 0x0AFF)],
}
REQUIRED_SCRIPTS = [
    "Han",
    "Hiragana",
    "Katakana",
    "Half-width katakana",
    "Hangul",
    "Arabic",
    "Hebrew",
    "Devanagari",
    "Thai",
    "Cyrillic",
    "Greek",
]


def check(condition: bool, what: str) -> None:
    if not condition:
        raise SystemExit(f"gen_cases: content minimum missed: {what}")


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte-to-unicode map, which ByteLevel uses."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs, strict=True)}


def scalar_values():
    yield from range(0xD800)
    yield from range(0xE000, 0x110000)


class Generator:
    def __init__(self, tokenizer_json: Path, checkpoint: Path):
        self.tok = Tokenizer.from_file(str(tokenizer_json))
        self.pre = self.tok.pre_tokenizer
        self.checkpoint = checkpoint
        self.sha256 = hashlib.sha256(tokenizer_json.read_bytes()).hexdigest()
        added = json.loads(tokenizer_json.read_text(encoding="utf-8"))["added_tokens"]
        self.added = [a["content"] for a in added]
        self.added_ids = [a["id"] for a in added]
        check(len(self.added) == 1283, f"1,283 added tokens in tokenizer.json, found {len(self.added)}")
        self.rng = random.Random(SEED)
        self.lines: list[str] = []
        self.texts: dict[str, str] = {}  # name -> text, encode cases

    def emit(self, record: dict) -> None:
        self.lines.append(json.dumps(record, ensure_ascii=False, separators=(",", ":")))

    def pieces(self, text: str) -> list[int]:
        lengths = []
        end = 0
        for _, (a, b) in self.pre.pre_tokenize_str(text):
            check(a == end and b > a, f"pre-tokenizer offsets tile the text ({a}, {b} after {end})")
            lengths.append(len(text[a:b].encode("utf-8")))
            end = b
        check(end == len(text), "pre-tokenizer offsets cover the text")
        return lengths

    def encode_case(self, name: str, text: str) -> None:
        check(name not in self.texts, f"unique case name {name}")
        text.encode("utf-8")  # no lone surrogates
        ids = self.tok.encode(text, add_special_tokens=False).ids
        decoded = self.tok.decode(ids, skip_special_tokens=False)
        self.emit({"name": name, "text": text, "ids": ids, "pieces": self.pieces(text), "decoded": decoded})
        self.texts[name] = text

    def corpus(self) -> None:
        code_bytes = 0
        languages = set()
        indent_tab = indent_space = False
        for path in sorted((CORPUS / "code").iterdir()):
            text = path.read_text(encoding="utf-8")
            inner = path.name.removesuffix(".txt")
            languages.add(CODE_LANGUAGES.get(Path(inner).suffix) or CODE_LANGUAGES[inner])
            code_bytes += len(text.encode("utf-8"))
            indent_tab |= re.search(r"^\t", text, re.M) is not None
            indent_space |= re.search(r"^ {2}", text, re.M) is not None
            self.encode_case(f"code/{inner}", text)
        check(code_bytes >= 50_000, f"code >= 50 KB, have {code_bytes}")
        check(len(languages) >= 5, f"code in >= 5 languages, have {sorted(languages)}")
        check(indent_tab and indent_space, "code indented with tabs and with spaces")

        ml_bytes = 0
        counts = dict.fromkeys(SCRIPTS, 0)
        devanagari_marks = 0
        for path in sorted((CORPUS / "multilingual").iterdir()):
            text = path.read_text(encoding="utf-8")
            ml_bytes += len(text.encode("utf-8"))
            for ch in text:
                cp = ord(ch)
                for script, ranges in SCRIPTS.items():
                    if any(lo <= cp <= hi for lo, hi in ranges):
                        counts[script] += 1
                if 0x0900 <= cp <= 0x097F and unicodedata.category(ch).startswith("M"):
                    devanagari_marks += 1
            self.encode_case(f"multilingual/{path.stem}", text)
        present = [s for s, n in counts.items() if n >= 100]
        check(ml_bytes >= 50_000, f"multilingual >= 50 KB, have {ml_bytes}")
        check(len(present) >= 15, f">= 15 scripts with >= 100 characters, have {present}")
        missing = [s for s in REQUIRED_SCRIPTS if counts[s] < 20]
        check(not missing, f"scripts present: {missing}")
        check(devanagari_marks >= 100, "Devanagari with combining marks")

        for stem in ["whitespace", "digits", "edge"]:
            lines = (CORPUS / f"{stem}.jsonl").read_text(encoding="utf-8").removesuffix("\n").split("\n")
            for i, line in enumerate(lines):
                self.encode_case(f"{stem}/{i}", json.loads(line))
        ws = "".join(self.texts[n] for n in self.texts if n.startswith("whitespace/"))
        for what, needle in [("\\r\\n", "\r\n"), ("tab", "\t"), ("U+00A0", " "), ("U+3000", "　")]:
            check(needle in ws, f"whitespace has {what}")
        check(" " in ws, "whitespace has U+2028")
        check(re.search(r"\r(?!\n)", ws) is not None, "whitespace has a lone \\r")
        digits = "".join(self.texts[n] for n in self.texts if n.startswith("digits/"))
        check(re.search(r"[0-9]{20}", digits) is not None, "a long digit run")
        check(re.search(r"[0-9]\.[0-9]", digits) is not None, "decimals")
        check(re.search("[０-９]", digits) is not None, "full-width digits")
        check(re.search("[٠-٩]", digits) is not None, "Arabic-Indic digits")
        edge = {self.texts[n] for n in self.texts if n.startswith("edge/")}
        for what, s in [("empty", ""), ("lone mark", "́"), ("U+0000", "\0"), ("U+FFFD", "�")]:
            check(s in edge, f"edge case {what}")
        check("\U0010ffff" in edge, "edge case U+10FFFF")

    def added_tokens(self) -> None:
        seps = ["", "word", " ", "", "\n", "中文", "12", "x", "  ", "<", "｜"]
        chunk = 24
        for k in range(0, len(self.added), chunk):
            parts = []
            for i, t in enumerate(self.added[k : k + chunk]):
                parts += [seps[i % len(seps)], t]
            self.encode_case(f"added/{k // chunk}", "".join(parts) + "end")
        # Unterminated prefixes and lone suffixes, which must stay ordinary text.
        for k in range(0, len(self.added), chunk):
            parts = []
            for t in self.added[k : k + chunk]:
                parts += [t[:-1], " ", t[1:], "\n"]
            self.encode_case(f"added-partial/{k // chunk}", "".join(parts))
        self.encode_case(
            "added-partial/named", "<｜User hello <dsml x </dsml <think> <｜end▁of▁sentence <｜Assistant｜"
        )
        joined = "".join(self.texts[n] for n in self.texts if n.startswith("added"))
        missing = [t for t in self.added if t not in joined]
        check(not missing, f"every added token at least once, missing {missing[:5]}")
        for prefix in ["<｜User", "<dsml"]:
            check(re.search(re.escape(prefix) + "(?!｜>|:)", joined) is not None, f"unterminated {prefix}")

    def external(self) -> None:
        examples = sorted((self.checkpoint / "encoding" / "tests").glob("test_output_*.txt"))
        check(len(examples) == 5, f"5 DeepSeek chat-format examples, have {len(examples)}")
        for path in examples:
            self.encode_case(f"chat/{path.stem}", path.read_text(encoding="utf-8"))
        for stem in TEACHER_TEXTS:
            self.encode_case(f"teacher/{stem}", (TEACHER / f"{stem}.txt").read_text(encoding="utf-8"))

    def runs(self) -> None:
        for what, ch in [("letter", "a"), ("space", " "), ("newline", "\n"), ("digit", "7")]:
            self.encode_case(f"run/{what}", ch * RUN)

    def fuzz_alphabet(self) -> list[tuple[int, object]]:
        def rng_range(lo: int, hi: int):
            return lambda r: chr(r.randint(lo, hi))

        def pick(items):
            return lambda r: r.choice(items)

        spaces = [" ", "  ", "\t", "\n", "\r", "\r\n", "\n\n", " ", "　", " ", " ", "\u0085"]
        spaces += ["\u000b", "\u000c", "᠎", "​", "﻿", " ", " ", " "]
        spaces += [chr(c) for c in range(0x2000, 0x200B)]
        digits = [chr(c) for base in [0x30, 0x660, 0x6F0, 0x966, 0x9E6, 0xE50, 0xFF10] for c in range(base, base + 10)]
        digits += ["½", "²", "①", "Ⅳ", "〇", "𝟘", "𑁦"]
        emoji = ["😀", "👍🏽", "👨‍👩‍👧", "❤️", "🏳️‍🌈", "🇵🇱", "🧑‍💻", "⃣", "#️⃣"]
        marks = [chr(c) for c in [*range(0x300, 0x370), 0x483, 0x591, 0x5B4, 0x64B, 0x93C, 0x94D, 0xE31, 0xE48]]
        marks += [chr(c) for c in [0x1AB0, 0x1DC0, 0x20D0, 0x302A, 0x3099, 0x309A, 0xFE20, 0x1D167, 0xE0100]]
        letters = [rng_range(0x391, 0x3C9), rng_range(0x410, 0x44F), rng_range(0x621, 0x64A), rng_range(0x5D0, 0x5EA)]
        letters += [rng_range(0x905, 0x939), rng_range(0xE01, 0xE2E), rng_range(0xC0, 0x17F), rng_range(0x10A0, 0x10FF)]
        added = self.added

        def added_fragment(r):
            t = r.choice(added)
            if r.random() < 0.5:
                return t
            a = r.randrange(len(t))
            return t[a : r.randint(a + 1, len(t))]

        def any_scalar(r):
            while True:
                c = r.randrange(0x110000)
                if not 0xD800 <= c <= 0xDFFF:
                    return chr(c)

        return [
            (20, rng_range(0x61, 0x7A)),
            (6, rng_range(0x41, 0x5A)),
            (10, pick(list("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"))),
            (6, rng_range(0x30, 0x39)),
            (4, pick(digits)),
            (6, rng_range(0x4E00, 0x9FA5)),
            (1, pick([chr(c) for c in [0x4DFF, 0x3400, 0x9FA6, 0x9FFF, 0xF900, 0x20000, 0x3007, 0x3005]])),
            (4, rng_range(0x3040, 0x309F)),
            (4, rng_range(0x30A0, 0x30FF)),
            (2, rng_range(0xFF61, 0xFF9F)),
            (3, rng_range(0xAC00, 0xD7A3)),
            (1, rng_range(0x1100, 0x11FF)),
            (4, pick(marks)),
            (12, pick(spaces)),
            (3, pick(emoji)),
            (4, added_fragment),
            (6, lambda r: r.choice(letters)(r)),
            (3, rng_range(0x2000, 0x2BFF)),
            (2, rng_range(0xFF01, 0xFF5E)),
            (2, rng_range(0x3000, 0x303F)),
            (1, pick([chr(c) for c in [*range(0x00, 0x20), *range(0x7F, 0xA0)]])),
            (2, any_scalar),
        ]

    def fuzz(self) -> None:
        alphabet = self.fuzz_alphabet()
        weights = [w for w, _ in alphabet]
        makers = [m for _, m in alphabet]
        for i in range(FUZZ_CASES):
            n = self.rng.randint(1, 24)
            parts = []
            for maker in self.rng.choices(makers, weights, k=n):
                s = maker(self.rng)
                parts.append(s * self.rng.randint(2, 5) if self.rng.random() < 0.1 else s)
            self.encode_case(f"fuzz/{i}", "".join(parts))
        check(FUZZ_CASES >= 5000, ">= 5,000 fuzz cases")

    def decode_only(self) -> None:
        vocab = self.tok.get_vocab(with_added_tokens=True)
        byte_ids = [vocab[c] for c in bytes_to_unicode().values()]
        size = self.tok.get_vocab_size(with_added_tokens=True)
        check(size == 129_280, f"129,280 IDs, have {size}")
        for i in range(DECODE_CASES):
            ids = []
            for _ in range(self.rng.randint(1, 12)):
                u = self.rng.random()
                if u < 0.45:
                    ids.append(self.rng.choice(byte_ids))
                elif u < 0.55:
                    ids.append(self.rng.choice(self.added_ids))
                else:
                    ids.append(self.rng.randrange(size))
            self.emit({"name": f"decode/{i}", "ids": ids, "decoded": self.tok.decode(ids, skip_special_tokens=False)})
        check(DECODE_CASES >= 2000, ">= 2,000 decode-only sequences")

    def sweep_lengths(self, cp: int) -> list[list[int]]:
        c = chr(cp)
        return [[b - a for _, (a, b) in self.pre.pre_tokenize_str(p + c * n + s)] for p, s, n in PROBES]

    def sweep(self) -> None:
        ranges = []
        prev = None
        for cp in scalar_values():
            lengths = self.sweep_lengths(cp)
            if prev is not None and prev[2] == lengths and prev[1] + 1 == cp:
                prev[1] = cp
            else:
                prev = [cp, cp, lengths]
                ranges.append(prev)
        covered = sum(last - first + 1 for first, last, _ in ranges)
        check(covered == 1_112_064, f"the sweep covers 1,112,064 scalar values, has {covered}")
        self.emit({"sweep": {"probes": PROBES, "ranges": ranges}})

    def check_sweep(self, line: str) -> None:
        """Checks a committed sweep line without the full sweep: its form, that its ranges are the maximal runs
        tiling every scalar value, and sweep_lengths at every range's first and last codepoint and at every
        SWEEP_STRIDE-th one."""
        record = json.loads(line)
        check(list(record) == ["sweep"] and isinstance(record["sweep"], dict), "the last line is the sweep")
        sweep = record["sweep"]
        check(list(sweep) == ["probes", "ranges"], "the sweep holds probes and ranges")
        check(sweep["probes"] == PROBES, f"the sweep's probes are {PROBES}")
        check(json.dumps(record, ensure_ascii=False, separators=(",", ":")) == line, "the sweep line is compact JSON")
        ranges = sweep["ranges"]
        expected = 0
        prev = None
        for first, last, lengths in ranges:
            check(first == expected and first <= last, f"the sweep's ranges tile the scalar values at {first:#x}")
            check(last < 0xD800 or first > 0xDFFF, f"the sweep's range {first:#x}..{last:#x} skips the surrogates")
            if prev is not None and prev[1] != 0xD7FF:
                check(prev[2] != lengths, f"the sweep's ranges are maximal at {first:#x}")
            stride = range(first + -first % SWEEP_STRIDE, last + 1, SWEEP_STRIDE)
            for cp in {first, last, *stride}:
                check(self.sweep_lengths(cp) == lengths, f"the sweep's lengths at {cp:#x}")
            expected = 0xE000 if last == 0xD7FF else last + 1
            prev = (first, last, lengths)
        check(expected == 0x110000, f"the sweep's ranges end at U+10FFFF, not {expected - 1:#x}")
        covered = sum(last - first + 1 for first, last, _ in ranges)
        check(covered == 1_112_064, f"the sweep covers 1,112,064 scalar values, has {covered}")

    def run(self, full: bool = True) -> bytes:
        """The file's bytes; without `full`, all but the last line, the sweep."""
        self.emit({"meta": {"tokenizers": tokenizers.__version__, "seed": SEED, "tokenizer_json_sha256": self.sha256}})
        self.corpus()
        self.added_tokens()
        self.external()
        self.runs()
        self.fuzz()
        self.decode_only()
        if full:
            self.sweep()
        return ("\n".join(self.lines) + "\n").encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DATA / "cases.jsonl")
    parser.add_argument("--check", action="store_true", help="compare with --out instead of writing it")
    parser.add_argument("--full", action="store_true", help="with --check: regenerate the sweep too")
    args = parser.parse_args(argv)
    if args.full and not args.check:
        parser.error("--full needs --check")
    checkpoint = os.environ.get("TTIOM_CHECKPOINT_DIR")
    if not checkpoint:
        parser.error("TTIOM_CHECKPOINT_DIR is not set")
    checkpoint = Path(checkpoint)
    generator = Generator(checkpoint / "tokenizer.json", checkpoint)
    fast = args.check and not args.full
    data = generator.run(full=not fast)
    if fast:
        if not args.out.is_file():
            print(f"gen_cases: {args.out} is missing", file=sys.stderr)
            return 1
        sweep = args.out.read_bytes().removesuffix(b"\n").rsplit(b"\n", 1)[-1]
        generator.check_sweep(sweep.decode("utf-8"))
        data += sweep + b"\n"
    corpus = sum(p.stat().st_size for p in CORPUS.rglob("*") if p.is_file())
    check(len(data) + corpus <= MAX_BYTES, f"cases.jsonl and the corpus <= 5 MB, have {len(data) + corpus}")
    if args.check:
        if not args.out.is_file() or args.out.read_bytes() != data:
            print(f"gen_cases: {args.out} differs from a fresh run; regenerate it", file=sys.stderr)
            return 1
        return 0
    args.out.write_bytes(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
