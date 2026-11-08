# SPDX-License-Identifier: Apache-2.0
"""scripts/test-writes: the disk-write report that scripts/quickcheck prints from its per-case writes file
(docs/TESTING_MANUAL.md § Test disk writes)."""

import re
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "test-writes"
MiB = 1 << 20
ENTRIES = (
    "test-writes: largest ctest entries, without their generated inputs, tt-metal's cache and logs and kernel compiles:"
)


def report(tmp_path, lines, *args):
    tsv = tmp_path / "writes.tsv"
    tsv.write_text("".join(f"{written}\t{name}\t{case}\n" for written, name, case in lines))
    result = subprocess.run([SCRIPT, *args, tsv], capture_output=True, text=True)
    return result.returncode, result.stdout.splitlines()


RUN = [
    (1 * MiB, "host_a", "a small case"),
    (12 * MiB, "host_a", "a case over the case budget"),
    (13 * MiB, "host_a", "-"),
    (70 * MiB, "pytest_host", "python/tests/x.py::test_big"),
    (5 * MiB, "pytest_host", "python/tests/x.py::test_split"),
    (4 * MiB, "pytest_host", "python/tests/x.py::test_split (tmpfs)"),
    (2 * MiB, "pytest_host", "python/tests/x.py::fx (fixture) (tmpfs)"),
    (300 * MiB, "pytest_host", "loader-fixtures (generated)"),
    (400 * MiB, "pytest_host", "-"),
    (200 * MiB, "gen_c", "-"),
    (200 * MiB, "gen_c", "(generated)"),
    (30 * MiB, "device_d", "-"),
    (25 * MiB, "device_d", "(tt-metal cache)"),
    *((MiB, f"host_{n}", "-") for n in range(6)),
]


def test_reports_cases_over_8_mib_entries_generated_inputs_and_the_disk_and_tmpfs_total(tmp_path):
    code, out = report(tmp_path, RUN)
    assert code == 0
    assert out == [
        f"test-writes: test cases over 8 MiB, disk and tmpfs ({tmp_path / 'writes.tsv'}):",
        "     70.0 MiB  pytest_host  python/tests/x.py::test_big  OVER THE 64 MiB OPT-IN LIMIT",
        "     12.0 MiB  host_a  a case over the case budget",
        "      9.0 MiB  pytest_host  python/tests/x.py::test_split  (4.0 MiB on tmpfs)",
        ENTRIES,
        "    106.0 MiB  pytest_host  (6.0 MiB on tmpfs)",
        "     13.0 MiB  host_a",
        "      5.0 MiB  device_d",
        "      1.0 MiB  host_0",
        "      1.0 MiB  host_1",
        "test-writes: generated inputs written: 500.0 MiB (budget 2048 MiB per cold run)",
        "    300.0 MiB  pytest_host  loader-fixtures (generated)",
        "    200.0 MiB  gen_c  (generated)",
        "test-writes: tt-metal's kernel cache rewritten (an estimate): 25.0 MiB (budget 512 MiB per run)",
        "     25.0 MiB  device_d  (tt-metal cache)",
        "test-writes: the tests wrote 130.0 MiB (disk 124.0 + tmpfs 6.0; budget 768 MiB)",
    ]


def test_a_run_over_768_mib_disk_and_tmpfs_together_is_flagged_over_budget_and_still_exits_0(tmp_path):
    code, out = report(tmp_path, [(700 * MiB, "a", "-"), (69 * MiB, "b", "x (tmpfs)")])
    assert code == 0
    assert out[-1] == "test-writes: the tests wrote 769.0 MiB (disk 700.0 + tmpfs 69.0; budget 768 MiB): OVER BUDGET"
    last = report(tmp_path, [(768 * MiB, "a", "-")])[1][-1]
    assert last == "test-writes: the tests wrote 768.0 MiB (disk 768.0 + tmpfs 0.0; budget 768 MiB)"


def test_generated_inputs_over_2_gib_are_flagged_over_budget(tmp_path):
    _, out = report(tmp_path, [(2049 * MiB, "g", "-"), (2049 * MiB, "g", "(generated)")])
    assert "test-writes: generated inputs written: 2049.0 MiB (budget 2048 MiB per cold run): OVER BUDGET" in out
    assert out[-1] == "test-writes: the tests wrote 0.0 MiB (disk 0.0 + tmpfs 0.0; budget 768 MiB)"


def test_a_tt_metal_cache_over_512_mib_is_flagged_over_budget_and_left_out_of_the_run(tmp_path):
    _, out = report(tmp_path, [(556 * MiB, "dev", "-"), (513 * MiB, "dev", "(tt-metal cache)")])
    assert (
        "test-writes: tt-metal's kernel cache rewritten (an estimate): 513.0 MiB (budget 512 MiB per run): OVER BUDGET"
        in out
    )
    assert out[-1] == "test-writes: the tests wrote 43.0 MiB (disk 43.0 + tmpfs 0.0; budget 768 MiB)"
    _, out = report(tmp_path, [(555 * MiB, "dev", "-"), (512 * MiB, "dev", "(tt-metal cache)")])
    assert "test-writes: tt-metal's kernel cache rewritten (an estimate): 512.0 MiB (budget 512 MiB per run)" in out


def test_a_missing_or_empty_file_reports_no_writes(tmp_path):
    missing = tmp_path / "missing.tsv"
    result = subprocess.run([SCRIPT, missing], capture_output=True, text=True)
    assert (result.returncode, result.stdout) == (0, f"test-writes: no writes recorded ({missing})\n")
    assert report(tmp_path, []) == (0, [f"test-writes: no writes recorded ({tmp_path / 'writes.tsv'})"])


def test_a_device_cases_own_tt_metal_cache_line_is_neither_a_case_nor_taken_from_its_entry_again(tmp_path):
    # The doctest listener leaves a device case's tt-metal cache bytes out of its line and writes them on a line of
    # their own; the guard's entry line has them too, and its "(tt-metal cache)" line takes them out once.
    _, out = report(
        tmp_path,
        [
            (3 * MiB // 2, "dev", "opens the device"),
            (10 * MiB, "dev", "opens the device (tt-metal cache)"),
            (12 * MiB, "dev", "-"),
            (21 * MiB // 2, "dev", "(tt-metal cache)"),
        ],
    )
    assert out == [
        ENTRIES,
        "      1.5 MiB  dev",
        "test-writes: generated inputs written: 0.0 MiB (budget 2048 MiB per cold run)",
        "test-writes: tt-metal's kernel cache rewritten (an estimate): 10.5 MiB (budget 512 MiB per run)",
        "     10.5 MiB  dev  (tt-metal cache)",
        "test-writes: the tests wrote 1.5 MiB (disk 1.5 + tmpfs 0.0; budget 768 MiB)",
    ]


def test_a_direct_run_without_entry_lines_counts_its_cases_and_leaves_its_generated_inputs_out(tmp_path):
    # A direct pytest or doctest run has no guard, so no "-" lines and no ctest name: its entry is the sum of its
    # cases, which already leave out the generated inputs (docs/TESTING_MANUAL.md § Measuring the writes).
    _, out = report(
        tmp_path,
        [
            (1 * MiB, "", "x.py::test_a"),
            (20 * MiB, "", "x.py::fx (fixture)"),
            (2 * MiB, "", "x.py::test_a (tmpfs)"),
            (100 * MiB, "", "mini_checkpoint (generated)"),
        ],
    )
    assert out == [
        f"test-writes: test cases over 8 MiB, disk and tmpfs ({tmp_path / 'writes.tsv'}):",
        "     20.0 MiB  (no ctest entry)  x.py::fx (fixture)",
        ENTRIES,
        "     23.0 MiB  (no ctest entry)  (2.0 MiB on tmpfs)",
        "test-writes: generated inputs written: 100.0 MiB (budget 2048 MiB per cold run)",
        "    100.0 MiB  (no ctest entry)  mini_checkpoint (generated)",
        "test-writes: the tests wrote 23.0 MiB (disk 21.0 + tmpfs 2.0; budget 768 MiB)",
    ]


def test_a_device_cases_kernel_compile_line_is_neither_a_case_nor_in_its_entry_nor_in_the_run_and_listed_apart(
    tmp_path,
):
    # The doctest listener leaves the temporaries of a cold kernel compile (what the case's reaped compiler processes
    # wrote outside tt-metal's cache) out of the case's line and puts them on a line of their own; the guard's entry
    # line has them too, so the report takes them out of it, like a generated input.
    _, out = report(
        tmp_path,
        [
            (1 * MiB, "dev", "invalid calls throw"),
            (13 * MiB, "dev", "invalid calls throw (kernel compile)"),
            (6 * MiB, "dev", "invalid calls throw (tt-metal cache)"),
            (21 * MiB, "dev", "-"),
            (6 * MiB, "dev", "(tt-metal cache)"),
        ],
    )
    assert out == [
        ENTRIES,
        "      2.0 MiB  dev",
        "test-writes: generated inputs written: 0.0 MiB (budget 2048 MiB per cold run)",
        "test-writes: tt-metal's kernel cache rewritten (an estimate): 6.0 MiB (budget 512 MiB per run)",
        "      6.0 MiB  dev  (tt-metal cache)",
        "test-writes: kernel compiles' temporaries (cold compiles, already in their entries): 13.0 MiB",
        "     13.0 MiB  dev  invalid calls throw (kernel compile)",
        "test-writes: the tests wrote 2.0 MiB (disk 2.0 + tmpfs 0.0; budget 768 MiB)",
    ]


def test_a_case_that_writes_over_8_mib_itself_beside_a_kernel_compile_is_still_listed(tmp_path):
    _, out = report(
        tmp_path,
        [
            (9 * MiB, "dev", "writes a lot"),
            (13 * MiB, "dev", "writes a lot (kernel compile)"),
            (22 * MiB, "dev", "-"),
        ],
    )
    assert out[:2] == [
        f"test-writes: test cases over 8 MiB, disk and tmpfs ({tmp_path / 'writes.tsv'}):",
        "      9.0 MiB  dev  writes a lot",
    ]
    assert out[-1] == "test-writes: the tests wrote 9.0 MiB (disk 9.0 + tmpfs 0.0; budget 768 MiB)"


def test_a_device_entrys_tt_metal_logs_are_neither_a_case_nor_in_its_entry_nor_in_the_run_and_listed_apart(tmp_path):
    # tt-metal truncates and rewrites its generated/ logs (inspector, watcher) in every device process; the guard puts
    # what an entry left there on a line of its own, and a case's share on "<case> (tt-metal logs)", which its own
    # line leaves out.
    _, out = report(
        tmp_path,
        [
            (3 * MiB // 2, "dev", "opens the stack"),
            (9 * MiB, "dev", "opens the stack (tt-metal logs)"),
            (12 * MiB, "dev", "-"),
            (5 * MiB, "dev", "(tt-metal logs)"),
            (5 * MiB // 2, "dev", "(tt-metal cache)"),
        ],
    )
    assert out == [
        ENTRIES,
        "      4.5 MiB  dev",
        "test-writes: generated inputs written: 0.0 MiB (budget 2048 MiB per cold run)",
        "test-writes: tt-metal's kernel cache rewritten (an estimate): 2.5 MiB (budget 512 MiB per run)",
        "      2.5 MiB  dev  (tt-metal cache)",
        "test-writes: tt-metal's logs (generated/, an estimate): 5.0 MiB (budget 64 MiB per run)",
        "      5.0 MiB  dev  (tt-metal logs)",
        "test-writes: the tests wrote 4.5 MiB (disk 4.5 + tmpfs 0.0; budget 768 MiB)",
    ]


def test_tt_metal_logs_over_64_mib_are_flagged_over_budget(tmp_path):
    _, out = report(tmp_path, [(70 * MiB, "dev", "-"), (65 * MiB, "dev", "(tt-metal logs)")])
    assert (
        "test-writes: tt-metal's logs (generated/, an estimate): 65.0 MiB (budget 64 MiB per run): OVER BUDGET" in out
    )
    assert out[-1] == "test-writes: the tests wrote 5.0 MiB (disk 5.0 + tmpfs 0.0; budget 768 MiB)"
    _, out = report(tmp_path, [(70 * MiB, "dev", "-"), (64 * MiB, "dev", "(tt-metal logs)")])
    assert "test-writes: tt-metal's logs (generated/, an estimate): 64.0 MiB (budget 64 MiB per run)" in out


def test_an_entry_whose_estimates_exceed_its_measured_bytes_shows_0_and_is_listed_apart(tmp_path):
    # engine_learned's lines in a back-to-back run, before the listener stopped counting a device child's logs twice:
    # its "-" line is smaller than its logs and compile lines together. The entry is 0, never negative, and the
    # overshoot is listed so the estimate that caused it can be found.
    _, out = report(
        tmp_path,
        [
            (0, "engine_learned", "learned"),
            (2744320, "engine_learned", "learned (kernel compile)"),
            (2378014, "engine_learned", "learned (tt-metal logs)"),
            (2781184, "engine_learned", "-"),
            (0, "engine_learned", "(tt-metal cache)"),
            (2378014, "engine_learned", "(tt-metal logs)"),
            (3 * MiB, "dev", "-"),
        ],
    )
    assert out == [
        ENTRIES,
        "      3.0 MiB  dev",
        "      0.0 MiB  engine_learned",
        "test-writes: generated inputs written: 0.0 MiB (budget 2048 MiB per cold run)",
        "test-writes: tt-metal's kernel cache rewritten (an estimate): 0.0 MiB (budget 512 MiB per run)",
        "      0.0 MiB  engine_learned  (tt-metal cache)",
        "test-writes: tt-metal's logs (generated/, an estimate): 2.3 MiB (budget 64 MiB per run)",
        "      2.3 MiB  engine_learned  (tt-metal logs)",
        "test-writes: kernel compiles' temporaries (cold compiles, already in their entries): 2.6 MiB",
        "      2.6 MiB  engine_learned  learned (kernel compile)",
        "test-writes: entries whose estimates (tt-metal's cache and logs, kernel compiles, generated inputs) exceed"
        " their measured bytes, shown as 0:",
        "      2.2 MiB  engine_learned",
        "test-writes: the tests wrote 3.0 MiB (disk 3.0 + tmpfs 0.0; budget 768 MiB)",
    ]
    assert not [line for line in out if re.search(r"(?<!\w)-\d", line)]
