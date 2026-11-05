# Testing: duration rules, disk writes, temp files and manual checks

## Test duration

Every Verification runs the Quickcheck, and parallel agents share the CPU and the one device, so slow tests slow every Worker down. The tests that run by default are kept fast, long tests are opt-in, and a test found too slow is fixed at once.

The **default set** is what the Quickcheck runs: the ctest labels `host` and `device`, which include the pytest items not marked `long` or `model`. The fullcheck steps other than `full` run the same set under their tools. The unit of time is one test case (a doctest `TEST_CASE`, a pytest item, or a ctest entry that runs one script). The thresholds and budgets below are for a quiet machine, but a time over one counts at any load (§ Too slow means fixed now, Under load).

**Quiet machine:** a 1-minute load average (the first field of `/proc/loadavg`) under the machine's physical core count (`lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l`; 16 on this machine). Every recorded time is given with its load.

| Time per test case | Rule |
|---|---|
| ≤ 5 s | the norm |
| 5 s – 15 min | made faster where possible (smaller input, fewer threads, a narrower seam, golden data instead of a REF run). If it cannot be, it stays in the default set only with a one-line reason at its registration or in the test (why it cannot be faster, why every Quickcheck needs it), and only within the budgets; otherwise it is opt-in |
| > 15 min | written only to implement or check one specific thing that has no faster check, and always opt-in |

Budgets of the default set, on a quiet machine:

- one ctest entry ≤ 60 s, except `pytest_host`, which is the sum of its items and counts only toward the `host` budget. A TIMEOUT ends a hung test; it does not make room for a slow one, so one above the label's default needs its reason at the registration (e.g. the sanitizer builds' slowdown);
- the Quickcheck's `host` tests ≤ 150 s and its `device` tests ≤ 120 s together, so that the Quickcheck stays under 5 minutes while other agents load the machine (`device` raised from 60 s on 2026-11-05 for the DENSE Epic's device tests);
- one device job (a `device-run --device` call, so also a whole `ctest -L device`) holds the device ≤ 15 min, preferably under 5. Longer device work is split into separate `device-run` jobs.

Recorded exceptions (the DENSE Epic's ×2 rule, `002-ENGINE/DENSE` § Test time); one is not too slow while a quiet rerun stays within 1.2 × its time here:

- `dense_blocks` (the entry; × 2 ≤ 60 s): 35.9 s at load 0.5–1.2 (36.4 s at load 11–19), × 2 = 71.8 s. HC's hyper-connection stages are composite TTNN ops, about 190 per real layer, and run in every part's cases; fused kernels are PERF's. The parts share one replay run and one allocation run (`test/dense/blocks/block_checks.hpp`). `002-ENGINE/DENSE/HC`; `002-ENGINE/DENSE/BLOCKS-ENTRY-SLOW` makes it faster.

### Opt-in tests

- `model` (ctest label, pytest marker): needs the full model or most of the RAM.
- `long` (ctest label, pytest marker): any other test too long for the default set. `ttiom_add_test(... LABEL long)` (TIMEOUT 3600 s by default; add `LOCKS device` or `ram` as needed); in Python `@pytest.mark.long`, run by the ctest entry `pytest_long`.
- A pytest run without `-m` leaves out the `model` and `long` items (`python/tests/conftest.py`; the summary says how many), so a plain run of a file or directory runs only the default set and its `device`/`ram` items skip without their lock. Any `-m` expression decides on its own (`-m model`, `-m long`, `-m "not device"`), and a test named by its node ID (`<file>::<test>`, `<file>::<test>[<id>]`, `<file>::<Class>`) runs without `-m`. `-k` does not select an opt-in test.
- Each opt-in test has its run command in a comment at its registration (or in the test file). A `long` test that opens the device runs as its own job, entry by entry, each within the device-hold limit:

```sh
ctest --test-dir build -L long                                                  # host-only long tests
scripts/device-run --device --timeout 900 -- ctest --test-dir build -R '^<name>$'  # one that opens the device
set -a; . .cswd/machine.env; set +a; uv run --project python pytest -m long python/tests/<file>
```

`scripts/fullcheck full` runs every test, opt-in ones included; its other steps leave out `model` and `long`.

### Keeping the coverage when a test is opt-in

- A test made opt-in (new, or moved out of the default set) leaves a fast default test of its crucial aspects: the one property, path or boundary that matters most, on the smallest input that shows it (one case, one layer, a small shape, a committed fixture), rather than a smaller copy of its whole scope. Whoever makes it opt-in writes that test in the same change.
- Every caught regression, direct (a failing test) or indirect (found by a review, a manual run, an opt-in test or a symptom elsewhere), gets its own regression test that fails without the fix, in the default set when it can be fast. A fix without one is incomplete.

### Measuring

- Per case, after `scripts/quickcheck`: `build/quickcheck-times.tsv`, one line `<seconds>\t<ctest name>\t<case>` for each doctest case and pytest item of the run. The Quickcheck lists the cases over 5 s before its summary line; `sort -rn build/quickcheck-times.tsv | head` shows the slowest. Any other run writes the same lines with `TTIOM_TEST_TIMES=<file>` set (`test/support/test_times.hpp`, `python/tests/conftest.py`). A ctest entry that runs one script is one case: its time is the entry's.
- ctest per entry: `build/quickcheck-host.log` and `build/quickcheck-device.log`.
- One entry's cases again, doctest: `build/test/<dir>/test_<area> --duration=true` with the entry's filter (`ctest --test-dir build -N -V -R '^<name>$'` shows it), under `scripts/device-run --device --timeout 300 --` when it opens the device.
- pytest items again: `set -a; . .cswd/machine.env; set +a; OMP_NUM_THREADS=4 uv run --project python pytest -m "not device and not model and not long" --durations=0 --durations-min=1` (`pytest_host` caps torch at 4 threads); the `device` items under `scripts/device-run --device --timeout 600 --`.
- `pytest_host` and `pytest_long` run under `eatmydata` when it is installed (its `fsync`/`fdatasync` are no-ops), and `pytest_host` has its temp dir on tmpfs (§ Test temp files), so that a big job on the temp disk does not make the convert tests' syncs and O_DIRECT reads, rather than the tests, slow. To match a `pytest_host` run by hand: `TTIOM_TMP_FAST=1 eatmydata uv run …` above; a `pytest_long` one: `eatmydata uv run …`.
- Give every time you record with its 1-minute load. The Quickcheck writes it at its start as the first line of `build/quickcheck.log`, and ends its slow-case heading, its PASS line and its FAIL lines that show the phase times with `load <start> at start, <now> now` (`?` when `/proc/loadavg` cannot be read).

### Too slow means fixed now

A test is too slow when it is over 5 s in the default set without a recorded reason, when an entry or a label is over its budget, when it hits its TIMEOUT, when the Quickcheck takes over 5 minutes, or when a device job holds the device over 15 minutes. Whoever finds it (any Worker, any check) acts on it at once:

- in the current Issue when the test is in its scope;
- otherwise captured as `.csw/docs/workflows/capture-issue.md` § Failing tests says, with the key `test:slow:<ctest name>[/<case>]` (the case exactly as `build/quickcheck-times.tsv` names it: a doctest case by its name, a pytest item by its full node ID, e.g. `test:slow:pytest_host/python/tests/convert/test_build.py::test_x`), or `test:slow:label:<label>` for a label over its budget, Priority `F0` when it breaks the Quickcheck limit, a TIMEOUT or the device-hold limit, else `F1`. The captured Issue makes the test faster, or opt-in with a fast default test of its crucial aspects (above).

**Under load.** A time over a threshold counts at any load. A test over its threshold while the machine is not quiet is still made faster when that keeps its coverage (the paths, properties and boundaries it checks); "it would pass on a quiet machine" is not a reason to leave it. The same holds for an entry, a label and the Quickcheck limit.

- The finder fixes or captures it as above, giving the time with its load. It does not re-time it before the capture.
- The captured Issue times it on a quiet machine first. It waits up to 60 minutes for one, touching the Claim; otherwise it uses its lowest-load runs and gives their load.
- It may end with that measurement alone only when that time is within the threshold and no faster version keeps the coverage. It then leaves a one-line reason at the test's registration or in the test, with both times and the Issue, e.g. `# ~4 s quiet, up to ~7 s at load ~29; no faster version keeps its coverage (002-ENGINE/<Issue>)`. That is a recorded reason, so a later time over the threshold while the machine is not quiet does not capture the case again; one on a quiet machine does.
- A case already in the scope of an open `test:slow:` Issue (under its key, or a test that Issue's Spec changes, e.g. a file it makes `long`) is named in the report, not captured again.

Planners budget the test time a change adds (`plan.md` § Verification), verifiers report the tests over these thresholds (from `build/quickcheck-times.tsv` and the per-entry logs), and reviewers raise them as findings (`docs/REVIEW.md` § Tests).

### Which language

- Tests of the C++ engine are C++ doctest tests, run by ctest, against the golden data where they need reference values (`docs/REFDATA.md` § Golden first). A Python test never stands in for an engine test.
- A Python oracle may write a committed C++ fixture or expected values; a fast default `--check` entry proves the committed file still matches it (`placement_oracle`, `host_tokenizer_*`, `loader_fixtures*`, `convert_bfp_cases`).
- A Python test runs by default only if it checks code a typical engine change can break, or code whose output the engine reads, and within the thresholds above: the converter (`python/tests/convert/`, which writes the Device Pack, the Engram File and the Model Directory), the data the engine or placement reads (the REF dump format, the shipped Usage Profile and routing traces), the clients that read the engine's output (quality's CLI, compare, ids, rows and texts), which an engine change to that output breaks, the scripts and the test infrastructure (device-run's locks and reset, `ttiom_add_test()`, the markers, the paths), and the fixture checks. Every other Python test is `long`: REF's and quality's oracle tests (CPU REF, the Teacher), which a typical engine change cannot break, since normal testing is golden-first. The Issues that change that code run them as focused tests and in `plan.md` § Verification.

## Test disk writes

Parallel agents run the Quickcheck many times an hour, and every byte a test writes goes to the shared disks (`TTIOM_TMP_DIR`'s, which also holds the Model Directory jobs' scratch, or tmpfs, which takes RAM: this machine has no swap). So the default tests write megabytes, not gigabytes, and a test that cannot is opt-in or made smaller at once, as for time.

**What counts:** `write_bytes` of Linux task I/O accounting (`/proc/<pid>/io`): the bytes a test's processes dirty in the page cache, counted when they are dirtied. It is independent of the load, counts subprocesses (once reaped; a pytest item also counts what its live children, such as a module fixture's server, wrote meanwhile), threads and writes through `mmap`, and counts files removed before they reach the disk, but not tmpfs (below), nor the workers of a killed process, which are orphaned and never reaped by the test's processes (`convert/test_build.py`'s SIGKILL test, ~20 MiB). A sparse file counts only the blocks written. It counts every disk write of the test, so it bounds what lands under the temp directory from above. A shared (session, package, module or class) fixture is a case of its own: the bytes its setup writes, or that a process it started writes while the tests run (`fixture_writes` in `python/tests/conftest.py`, as `convert/test_build.py`'s reference build), are on its own line (`<file>::<fixture> (fixture)`) and held to the thresholds below, and the item that sets it up is judged on its own bytes. Share such a fixture rather than copy it per test: its bytes count once.

**On tmpfs** (`pytest_host`'s temp dir, § Test temp files), which `write_bytes` leaves out, the conftest also gives each pytest item and shared fixture a line `<case> (tmpfs)`: the blocks it holds under pytest's base temp directory and `TMPDIR` when its call ends (before the teardown, which removes a passing test's `tmp_path`) or its setup ends (a shared fixture), counting the directories made meanwhile and the growth of those a shared fixture made (and, for `fixture_writes.measured(pid, dir)`, what the process adds to `dir`). Files removed before then freed their RAM and are not counted; a direct run on disk counts them. A case's disk and tmpfs bytes together are held to the thresholds below, and the run budget counts both.

Writes to the device, to `TTIOM_MODEL_DIR` and `TTIOM_DATA_DIR` (the Model Directory, REF dumps, golden data) and to committed fixtures are counted separately, by the Issues that write them: no default test writes to any of them.

| Bytes per test case (a doctest `TEST_CASE`, a pytest item or shared fixture, a ctest entry that runs one script) | Rule |
|---|---|
| ≤ 8 MiB | the norm |
| 8–64 MiB | made smaller where possible (smaller synthetic shapes; sparse files and sparse copies (`ttiom.convert.testing.copy_sparse`) where the format allows; one shared copy instead of one per test, a test's own directory hard-linking the shared, read-only large files and copying only the one it changes, as `convert/test_verify.py`'s `copy` and `test_model_dir.cpp`'s `ModelCopy` do; in-memory buffers). If it cannot be, it stays in the default set only with a one-line reason in the test (why it cannot be smaller), and only within the run budget |
| > 64 MiB | opt-in (`long` or `model`) |

**Budget of the default set:** one Quickcheck's tests (`host` and `device`) write ≤ 768 MiB in all, disk and tmpfs together, not counting generated inputs (below) and tt-metal's kernel cache (next paragraph), which have budgets of their own. About 1000 default cases run, so the case thresholds alone do not bound a run. Two floors set the number: the Pack's data offset D is 16 MiB by the format (`docs/formats.md`), so each of the dozen default tests that writes or changes a Pack header of its own writes at least that (~200 MiB in all); and `convert/test_build.py` runs six full builds of ~37 MiB each at the narrowest mini shape (D, and the two Engram `wkv` tensors at the minimum `hidden` and `hc_mult` 1), BUILD's only default runs of a real kill (two of them), `--restart`, `--jobs 3` and a failing copy check (~222 MiB). A warm run writes ~630 MiB, disk and tmpfs.

**tt-metal's kernel cache** (`$TT_METAL_CACHE/tt-metal-cache`, else `~/.cache/tt-metal-cache`) is rewritten by tt-metal at every device open, ~10 MiB per device process or per-case device open, outside the temp directory and not by a test. So it is counted apart: the guard gives each entry with the `device` lock a line `(tt-metal cache)`, the sizes of the files there that changed while it ran (an estimate: the device lock keeps other device processes out of the window, not every writer), left out of its entry and the run budget. The case lines leave it out too: in such an entry the guard names the cache to the test (`TTIOM_TEST_TT_METAL_CACHE`), and a doctest case that wrote over 1 MiB has the files changed there during it left out of its line and put on a line `<case> (tt-metal cache)` of its own, so a device case is judged on its own bytes (e.g. `device_dense_runtime`'s hook case: 24.5 MiB in all, 1.0 MiB its own). A pytest item is not netted: no default one opens the device in its process. **Its budget is 512 MiB per run** (~210 MiB today), for the DENSE device entries to come, each adding its own share (~10–40 MiB); a new device test that opens the device per case shows here.

**Generated inputs are written once per machine, not per run.** A deterministic input that many tests read is written once while what it is made from stays the same, into one cache that every checkout and build tree of the machine shares, `$TTIOM_TMP_DIR/ttiom-cache/<name>-<key>` (on disk: not in `pytest_host`'s tmpfs `TMPDIR`, whose RAM it would hold), so that a run whose generated inputs some checkout already wrote writes none of them:

- a ctest entry that generates a directory for other tests (a `FIXTURES_SETUP`: `loader_fixtures`, `cache_fixtures`, `placement_oracle`, `convert_bfp_cases`, `convert_mini_dir`) is registered with `ttiom_add_test(... OUTPUT <dir> INPUTS <path>...)`. `<dir>` is a symlink to the cache entry `<name>-<key>`, keyed on the SHA-256 of the command and the inputs' contents (with `<dir>`, its parent and the checkout named alike, so other checkouts and build trees share it). The guard runs the command only when the entry is missing, with `<dir>` in its arguments replaced by a new temp dir in the cache that becomes the entry on success; otherwise it links `<dir>` and passes without running (`<name>: <dir> is up to date`). Its inputs are the generator's own files and what it reads, and `TTIOM_PYTHON_INPUTS` (the ttiom package, `pyproject.toml`, `uv.lock`) when it imports ttiom (`placement_oracle` names only `pyproject.toml` and `uv.lock`: it imports numpy and xxhash). A generated input over 64 MiB says why at its registration (`test/loader/CMakeLists.txt`, `test/placement/CMakeLists.txt`, `test/convert/CMakeLists.txt`);
- a pytest session fixture of that kind uses `cached_dir(name, write, inputs)` (`python/tests/conftest.py`): the cache entry `<name>-<key>`, keyed the same way (the checkout's files by their relative paths) and on the file that defines `write` (a lambda's or local function's test file) (`mini_checkpoint`, `mini_ista`, `convert/test_verify.py`'s loader fixtures). A test that only reads its files reads them in place or through symlinks (its `tmp_path` may be on another file system), and copies only what it changes.

An entry's files are read only, so a test that writes into one fails instead of changing it for every later run. Each use touches `<name>-<key>.used`; writing a name's new entry removes that name's entries unused for 24 h, and a removed entry, or a dangling `<dir>` link, is written again by the next run that needs it. `scripts/clean-tmp` leaves the cache alone: it is no checkout's.

Only a deterministic output whose every input is in the key qualifies; the code under test is in the key (the ttiom package), so a change to it writes the output again in the next run. A test of the writer itself (its determinism, its size) still writes. **Their own budget:** the bytes a generated input's write takes are on a line of their own (`(generated)`: an OUTPUT entry that ran, `<name> (generated)` for `cached_dir`), left out of the item or fixture it ran in, of the case thresholds and of the run budget. A run that writes them all (the first after a change to the ttiom package or its lock, or on a machine without them) writes ≤ **2 GiB** of them (~1.6 GiB today: the loader fixtures and their determinism copy ~630 MiB, the loader fixtures for pytest ~300 MiB, the placement inputs ~200 MiB, the mini Model Directory ~150 MiB, the BFP cases ~140 MiB, the mini sources and Pack ~190 MiB).

**Opt-in tests** state their bytes in the comment at their registration, next to their run command (e.g. `# ~1.2 GB under TMPDIR: four fake IQ2_XS shards`), and those writing gigabytes remove their files when done (a fixture's teardown) or share one copy per session.

### Measuring writes

- After `scripts/quickcheck`: `build/quickcheck-writes.tsv`, one line `<bytes>\t<ctest name>\t<case>` for each doctest case, pytest item and shared fixture that wrote (`… (fixture)`), what each held on tmpfs (`… (tmpfs)`), each generated input written (`… (generated)`), what each device entry rewrote in tt-metal's kernel cache (`(tt-metal cache)`; a device case's share `… (tt-metal cache)`, which the report does not list), and one with case `-` for each ctest entry (the test guard's, all of the entry's processes, on disk). On a pass, the Quickcheck prints `scripts/test-writes`' report: the cases over 8 MiB, disk and tmpfs together (those over 64 MiB marked `OVER THE 64 MiB OPT-IN LIMIT`), the 5 largest entries without their generated inputs, the generated inputs with their total (flagged `OVER BUDGET` above 2 GiB), tt-metal's kernel cache with its total (flagged `OVER BUDGET` above 512 MiB), and the run total, disk + tmpfs, flagged `OVER BUDGET` above 768 MiB; its exit code does not change.
- Any other run writes the same lines with `TTIOM_TEST_WRITES=<file>` set (`test/support/test_times.hpp`, `python/tests/conftest.py`, `cmake/ttiom-test-guard.sh`); `scripts/test-writes <file>` prints the same report (a run without the guard, e.g. one pytest file, has no entry lines and no ctest name: its entry, `(no ctest entry)`, is the sum of its cases), `sort -rn <file> | head` the largest lines. One pytest file: `set -a; . .cswd/machine.env; set +a; TTIOM_TEST_WRITES=$TMPDIR/w.tsv uv run --project python pytest <file>` (machine.env sets `TTIOM_TMP_DIR`; the conftest puts `TMPDIR` under it).
- The fullcheck steps with tests write `build-fullcheck/<step>-writes.tsv` and end their log with the report.

### Too many bytes means fixed now

A test writes too much when a default case is over 8 MiB without a recorded reason, over 64 MiB at all, or when a default run is over 768 MiB (disk and tmpfs, without generated inputs); generated inputs write too much when one over 64 MiB has no reason at its registration, or a run's are over 2 GiB (key `test:writes:generated`); tt-metal's kernel cache, when a run's is over 512 MiB (key `test:writes:<ctest name>/(tt-metal cache)` for the entry that put it over, `F1`: it is outside the run budget). As for time (§ Too slow means fixed now), whoever finds it fixes it in the current Issue when the test is in its scope, otherwise captures it (`.csw/docs/workflows/capture-issue.md` § Failing tests) with the key `test:writes:<ctest name>[/<case>]` (the case as `build/quickcheck-writes.tsv` names it), or `test:writes:run` for a Quickcheck over its budget, Priority `F0` when the case alone puts the run over 768 MiB, else `F1`. The captured Issue makes the test smaller, or opt-in with a fast default test of its crucial aspects (§ Keeping the coverage when a test is opt-in). A case already in the scope of an open `test:writes:` Issue is named in the report, not captured again.

Planners budget the bytes a change adds next to its time (`plan.md` § Verification), verifiers report the cases over these thresholds (from `build/quickcheck-writes.tsv`), and reviewers raise them as findings (`docs/REVIEW.md` § Tests).

## Test temp files

Every checkout's test runs keep their temp files in a directory of its own, `$TTIOM_TMP_DIR/<checkout dir name>/` (e.g. `/v/data1/tmp/002-ENGINE.TEST-TMP-CLEANUP/` for that Issue's Worktree), so that one command removes them all and nothing else:

- `scripts/lib/machine.sh` (quickcheck, fullcheck), `scripts/device-run` and the pytest conftests (`ttiom.paths.apply_tmp_dir()`) create it and make it `TMPDIR`. Everything that follows `TMPDIR` lands there: pytest's numbered base temp directories (`pytest-of-<user>/pytest-N`; `pytest.ini`'s `tmp_path_retention_policy = failed` removes a passing run's, and of failing runs the last 3 keep their failed tests' directories; `pytest_host`: below), Python's `tempfile`, `mktemp`, the C++ tests' `temp_directory_path()`, uv's locks, and OpenMPI's session directory. The scripts also set `OMPI_MCA_btl_sm_backing_directory` to it, so OpenMPI's shared-memory segments (`sm_segment.*`, one per device test process) go there instead of `/dev/shm`.
- **tmpfs for `pytest_host`:** the ctest entry `pytest_host` sets `TTIOM_TMP_FAST=1`, and with the machine.env key `TTIOM_TEST_TMP_DIR` set (here `/dev/shm/ttiom-tests`) `apply_tmp_dir()` uses `$TTIOM_TEST_TMP_DIR/<checkout dir name>/` instead. On the shared disk, the convert tests' syncs and O_DIRECT reads (`verify._Reader`) wait behind a Model Directory job (a TIMEOUT at load ~15; `002-ENGINE/QUICKCHECK-OVER-BUDGET`). Direct pytest runs, `pytest_device`, `pytest_model` and `pytest_long` stay on `TTIOM_TMP_DIR`; `pytest_long`'s session fixtures (the ISTA, engram and config ones) would take ~4.5 GB of RAM on tmpfs. On tmpfs O_DIRECT falls back to buffered reads, so `python/tests/convert/test_direct_read.py` keeps that path covered on the disk temp dir.
  - **It takes RAM** (no swap on this machine). Measured peak: ~1.3 GB while `pytest_host` runs. The entry runs pytest with `-o tmp_path_retention_policy=failed -o tmp_path_retention_count=1`, so a passing session removes its whole directory: 0 after it.
  - A failed session keeps its whole directory, session fixtures included (~1.3 GB for `pytest_host`). So does one ended by a ctest TIMEOUT or a kill, which also keeps its `.lock` (pytest itself would keep that for 3 days). Under the flag, `apply_tmp_dir()` removes such sessions of the checkout when the next one starts: those whose `.lock` names a dead PID, and those without one that are over 60 s old. A live session is kept. So at rest a checkout holds at most its last failed or killed session (up to ~1.3 GB) until its next `pytest_host` run, `scripts/clean-tmp` or a reboot.
- **Cleanup:** a Worker removes its checkout's directories with `scripts/clean-tmp`, run in its Worktree, after its Issue is merged (after `cswctl status <id> done`), canceled or failed for good, before `cswctl cleanup`. A failed Issue kept for investigation keeps its files with its Worktree. A Worker runs it in any scratch worktree it made (the verifier's tip worktree, the Epic closer's), before removing it.
- **Never in use, never another's:** the script removes only its own checkout's directories (it takes no name), and nothing while a process has its working directory, an open file or a mapping there: it lists those processes and exits 75, and never kills them. It refuses the main checkout's directory, also from a checkout elsewhere with the main checkout's directory name. That directory, the old shared `$TTIOM_TMP_DIR/pytest-of-<user>/`, the rest of `TTIOM_TMP_DIR` and `/dev/shm` are the user's, except the checkout's own directory under `TTIOM_TEST_TMP_DIR` (above), which the script removes under the same rules.
- **The generated-input cache** `$TTIOM_TMP_DIR/ttiom-cache/` is the machine's, shared by every checkout and build tree, not one checkout's: `scripts/clean-tmp` leaves it alone. Its entries unused for 24 h go when their name's next entry is written (§ Test disk writes), so it holds about one set of generated inputs (~1.3 GiB: `loader_fixtures_deterministic` keeps an empty entry) per set of inputs in use. Removing it by hand is safe while no test runs; the next runs write what they need again.
- **Semaphores:** `multiprocessing`'s named semaphores (`/dev/shm/sem.mp-<random>`) have random names in the shared `/dev/shm`, so nobody can tell whose they are; the resource tracker unlinks them when the program exits. A test that kills a process using a spawn or forkserver pool (and so its tracker) gives its semaphores a prefix of its own and unlinks them itself, as `python/tests/convert/test_build.py` § SIGKILL does.

## Manual checks

The slower checks below are run by hand: from time to time, before a release, after changes to concurrency or memory ownership, or when an Issue's `plan.md` recommends them under `## Manual checks`.

One command runs them: `scripts/fullcheck [STEP...]`, all steps when none are given; `scripts/fullcheck --list` lists them. Each step builds in its own directory under `build-fullcheck/` (`static` and `watcher` use `build/`) and logs to `build-fullcheck/<step>.log`. The steps with tests run them through `scripts/device-run`: the `host` tests in one job without the device lock (`--timeout 1800`), then each `device` test in a job of its own (`--device --timeout 900`), so that no job holds the device over the device-hold limit even under valgrind. device-run resets the device after a failed device job; its `device-run:` messages are in the step's log. `full` has no outer device-run: its build is configured with `-DTTIOM_TEST_TAKE_LOCKS=ON`, and the test guard runs each test that declares locks through its own `device-run` with only those locks, the test's own timeout and a 300 s lock wait. Each device or RAM hold is then one test, a failing device test gets its own reset, and a lock busy for longer fails that test; the two profile pytests, which take their locks per job, skip with a note after their lock-wait budget instead. Only that build adds the 960 s lock margin to the ctest TIMEOUTs (`cmake/TtiomTest.cmake`), so in `build/` a test with locks keeps its own limit. The run ends with a table of step, result, time and log, and exits non-zero if any step failed.

| Step | Time | Catches | Recommend after |
|---|---|---|---|
| `static` | ~10 s | cppcheck and clang-tidy findings (bug-prone patterns, performance, the clang static analyzer) | any C++ change |
| `asan` | ~1 min | out-of-bounds and use-after-free accesses, leaks, undefined behaviour in our code | memory ownership, buffers, indexing |
| `tsan` | ~1 min | data races in our code | threads, atomics, the thread pool |
| `memcheck` | ~30 min | uninitialised reads and leaks, without recompiling with sanitizers | memory ownership, when ASan is not enough |
| `watcher` | ~1 min | device faults: bad NoC transactions, circular-buffer overflows, kernel asserts | device kernels and ops |
| `clang` | ~1 min | warnings from a second compiler (clang-20, `-Wall -Wextra -Werror`) | any C++ change |
| `full` | ~1 h (the REF = hook pytest ~40 min of it); up to ~5 h when other Workers hold the locks long | every test, including labels `model` and `long`, each with its own locks | before a release; model-path changes; new tt-metal packages |

### Reading the results

- **`static`:** `file:line: error: … [check-name]`. Fix the code; if the check is wrong for that line, silence it there with `// NOLINT(check-name)` and the reason.
- **`asan`:** the report names the error kind, the access stack, and the allocation and free stacks; fix at the first frame in our code. UBSan errors stop the test (`-fno-sanitize-recover=all`).
- **`tsan`:** `WARNING: ThreadSanitizer: data race` with both stacks. tt-metal's internals are suppressed, so a report that names our code is real.
- **`memcheck`:** ctest runs the tests (all but `model` and `long`) with `TTIOM_TEST_WRAPPER` set to the valgrind command, in a build configured with `TTIOM_TEST_TIMEOUT_FACTOR=20`. The test guard puts the wrapper before this project's test executables only, so pytest runs without it. Each process writes `build-fullcheck/memcheck/valgrind.<pid>.log`; the step's log lists each one's `Command:` and `ERROR SUMMARY:` lines, and then the logs with errors. For uninitialised values, look at "Uninitialised value was created by".
- **`watcher`:** search the log for `Watcher detected`; `docs/DEBUGGING.md` § Watcher explains the dumps.
- **`clang`:** compiler errors and warnings in the log, as usual.
- **`full`:** like the Quickcheck. `model` tests need the model files, which their own Issues set up. The two profile pytests that take the ram and gpu locks per job run as their own entries, `pytest_model_profile_*`. Each waits for its locks up to a 3600 s budget, then stops its job and skips with a note in the `-rs` summary: that the profile pytest timed out, which lock it waited for and how long. `pytest_model` declares no lock, so its `ram`-marked pytests skip; its `-rs` summary lists them, and `--durations=0` the time of each pytest. `build-fullcheck/full.junit.xml` has each test's time and output, the skipped ones' `SKIP:` lines included.

More on each tool: `docs/DEBUGGING.md`.

### Suppressions

`scripts/sanitizers/{lsan,tsan,valgrind}.supp` hide reports from code we don't own (OpenMPI's leaks, tt-metal's uninstrumented threads). Add an entry only for such code, with a comment saying why; never suppress a report from our own code.
