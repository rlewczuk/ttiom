# SPDX-License-Identifier: Apache-2.0
"""The examples of docs/formats.md, read from the document at test time so that a change to it fails the tests."""

import re
from pathlib import Path

FORMATS_MD = Path(__file__).resolve().parents[3] / "docs" / "formats.md"


def section(title: str) -> str:
    """The text from the `## `/`### ` heading `title` to the next heading of the same or a higher level."""
    lines = FORMATS_MD.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"(#{2,3}) (.*)$", line)
        if m and m.group(2).strip() == title:
            level = len(m.group(1))
            end = next(
                (j for j in range(i + 1, len(lines)) if re.match(rf"#{{1,{level}}} ", lines[j])),
                len(lines),
            )
            return "\n".join(lines[i + 1 : end])
    raise AssertionError(f"no heading {title!r} in {FORMATS_MD}")


def _fenced_block(text: str, start: int, lang: str = "") -> str:
    m = re.compile(rf"^```{lang}\n(.*?)^```", re.M | re.S).search(text, start)
    assert m, f"no ```{lang} block in the section"
    return m.group(1)


def usage_profile_example() -> bytes:
    """The 192 bytes of the hexdump after `**Example:**` in § Usage Profile."""
    text = section("Usage Profile")
    start = text.index("**Example:**")
    data = bytearray()
    for line in _fenced_block(text, start).splitlines():
        hexpart = line.split("|", 1)[0].split(None, 1)[1]
        data += bytes.fromhex(hexpart)
    assert len(data) == 192, len(data)
    return bytes(data)


def reading_example():
    """The `read_trace` of the first ```python block of § Python reading example, exec'd into a fresh namespace."""
    namespace: dict = {}
    exec(_fenced_block(section("Python reading example"), 0, "python"), namespace)
    return namespace["read_trace"]
