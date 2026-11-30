# Testing: running tests, duration rules, disk writes, temp files and manual checks

## Running tests

Every test has exactly one ctest label:

- `host`: no device, under ~16 GB of RAM, no Model Directory and no weight payloads;
- `device`: opens the device; fixture-sized;
- `model`: the full model, from the Model Directory or the source weights;
- `long`: any other test too long for the default set (opt-in).

`host` and `device` are the default set. Tests are registered with `ttiom_add_test()` (`cmake/TtiomTest.cmake`), which sets the label, the timeout and the skip rules. Each area has one doctest executable `test_<area>`, built from `test/test_<area>.cpp` and registered as `<label>_<area>`.

- `scripts/quickcheck`: the style check, the build, then the `host` and `device` tests, in under 7.5 minutes. It prints one summary line; the log is `build/quickcheck.log`.
- `scripts/fullcheck`: the slow checks run by hand (§ Manual checks), including `full`, every test with all labels.

Plain ctest, after building (the test presets `host`, `device`, `model` and `long` select the same labels, e.g. `ctest --preset host`):

```sh
ctest --test-dir build -L host
scripts/device-run --device -- ctest --test-dir build -L device
ctest --test-dir build -L long
ctest --test-dir build-fullcheck/full     # every test, each under its own locks (configured by scripts/fullcheck full)
```

The Python tests live in `python/tests/`. ctest runs them as `pytest_host`, `pytest_host_convert`, `pytest_host_eval` and `pytest_host_ref` (`python/tests/convert`, `eval` and `ref`; `pytest_host` the rest), `pytest_device`, `pytest_model` (the `model` items that need no lock), `pytest_model_ram` (the `model` and `ram` items, holding the ram lock), the two GPU/REF profile pytests in entries of their own (`pytest_model_profile_resume`, `pytest_model_profile_ref`) and `pytest_long`. Directly, with the machine values loaded so `tmp_path` lands under `TTIOM_TMP_DIR`:

```sh
set -a; . .cswd/machine.env; set +a; uv run --project python pytest
```

Their markers (`python/tests/conftest.py`; `--strict-markers` is on):

- `device`, `ram`: skipped unless that lock is in `TTIOM_LOCKS_HELD`, so run under `scripts/device-run --device` or `--ram`;
- `model`, `long`: left out of a run without `-m` (§ Opt-in tests);
- `needs("TTIOM_<X>", ...)`: skipped while one of these path options is unset (`docs/DEVEL.md` § Path options).

## Test duration

Every Verification runs the Quickcheck, and parallel agents share the CPU and the one device. The tests that run by default are kept fast, long tests are opt-in, and a test found too slow is fixed at once.

The **default set** is what the Quickcheck runs: the ctest labels `host` and `device`, which include the pytest items not marked `long` or `model`. The fullcheck steps other than `full` run the same set under their tools. The unit of time is one test case (a doctest `TEST_CASE`, a pytest item, or a ctest entry that runs one script). The thresholds and budgets are for a quiet machine, but a time over one counts at any load, except a label's budget (§ Too slow means fixed now, Under load).

**Quiet machine:** both
- a 1-minute load average under the machine's physical core count (`lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l`; 16 here), and
- idle disks: an I/O pressure under 5, the `avg60` field of the `full` line of `/proc/pressure/io`, read before the run. It is machine-wide, so a job on any disk makes the machine not quiet; `iostat -dx` names the disk.

Every recorded time is given with its load and I/O pressure.

| Time per test case | Rule |
|---|---|
| ≤ 10 s | the norm |
| 10 s – 22.5 min | made faster where possible (smaller input, fewer threads, a narrower seam, golden data instead of a REF run). If it cannot be, it stays in the default set only with a one-line reason at its registration or in the test (why it cannot be faster, why every Quickcheck needs it), and only within the budgets; otherwise it is opt-in |
| > 22.5 min | written only to implement or check one specific thing that has no faster check, and always opt-in |

Budgets of the default set, on a quiet machine:

- one ctest entry ≤ 90 s, except the `pytest_host*` entries, each the sum of its items, which count only toward the `host` budget. A TIMEOUT ends a hung test; it does not make room for a slow one, so one above the label's default needs its reason at the registration (e.g. the sanitizer builds' slowdown);
- the Quickcheck's `host` tests ≤ 225 s (the wall time of its host phase, whose entries run in parallel, § Measuring) and its `device` tests ≤ 240 s together, so that the Quickcheck stays under 7.5 minutes while other agents load the machine. A label's budget is judged on a quiet machine only (§ Under load);
- one device job (a `device-run --device` call, so also a whole `ctest -L device`) holds the device ≤ 22.5 min, preferably under 7.5. Longer device work is split into separate `device-run` jobs.

### Opt-in tests

- `model` (ctest label, pytest marker): needs the full model or most of the RAM.
- `long` (ctest label, pytest marker): any other test too long for the default set. `ttiom_add_test(... LABEL long)` (TIMEOUT 5400 s by default; add `LOCKS device` or `ram` as needed); in Python `@pytest.mark.long`, run by the ctest entry `pytest_long`.
- A pytest run without `-m` leaves out the `model` and `long` items (the summary says how many), so a plain run of a file or directory runs only the default set and its `device`/`ram` items skip without their lock. Any `-m` expression decides on its own (`-m model`, `-m long`, `-m "not device"`), and a test named by its node ID (`<file>::<test>`, `<file>::<test>[<id>]`, `<file>::<Class>`) runs without `-m`. `-k` does not select an opt-in test.
- Each opt-in test has its run command in a comment at its registration (or in the test file). A `long` test that opens the device runs as its own job, entry by entry, each within the device-hold limit:

```sh
ctest --test-dir build -L long                                                  # host-only long tests
scripts/device-run --device --timeout 1350 -- ctest --test-dir build -R '^<name>$'  # one that opens the device
set -a; . .cswd/machine.env; set +a; uv run --project python pytest -m long python/tests/<file>
```

`scripts/fullcheck full` runs every test, opt-in ones included; its other steps leave out `model` and `long`. With systemd-oomd active, a long run can be killed with its whole session; turn it off first (`docs/SETUP.md` § systemd-oomd).

### Keeping the coverage when a test is opt-in

- A test made opt-in leaves a fast default test of its crucial aspects: the one property, path or boundary that matters most, on the smallest input that shows it, rather than a smaller copy of its whole scope. Whoever makes it opt-in writes that test in the same change.
- Every caught regression, direct (a failing test) or indirect (found by a review, a manual run, an opt-in test or a symptom elsewhere), gets its own regression test that fails without the fix, in the default set when it can be fast. A fix without one is incomplete.

### Measuring

- Per case, after `scripts/quickcheck`: `build/quickcheck-times.tsv`, one line `<seconds>\t<ctest name>\t<case>` for each doctest case and pytest item. The Quickcheck lists the cases over 10 s before its summary line. Any other run writes the same lines with `TTIOM_TEST_TIMES=<file>` set (`test/support/test_times.hpp`, `python/tests/conftest.py`). A ctest entry that runs one script is one case: its time is the entry's.
- ctest per entry: `build/quickcheck-host.log` and `build/quickcheck-device.log`. The `host` entries run in parallel (`ctest -j ${TTIOM_QUICKCHECK_JOBS:-4}`), so their times overlap; entries with wall-clock bounds and the `host_hostexp_*` suites with big thread pools are `RUN_SERIAL` and run alone after the parallel entries drain. The host phase is about its longest parallel chain plus the `RUN_SERIAL` entries' sum; the device entries run one at a time.
- One doctest entry's cases again: `build/test/<dir>/test_<area> --duration=true` with the entry's filter (`ctest --test-dir build -N -V -R '^<name>$'` shows it), under `scripts/device-run --device --timeout 450 --` when it opens the device.
- pytest items again: `set -a; . .cswd/machine.env; set +a; OMP_NUM_THREADS=4 uv run --project python pytest -m "not device and not model and not long" --durations=0 --durations-min=1` (the `pytest_host*` entries cap torch at 4 threads); the `device` items under `scripts/device-run --device --timeout 900 --`.
- The `pytest_host*` entries and `pytest_long` run under `eatmydata` when it is installed, and the `pytest_host*` entries have their temp dir on tmpfs (§ Test temp files), so that another job on the temp disk does not make the tests' syncs and O_DIRECT reads slow. To match a `pytest_host*` run by hand: `TTIOM_TMP_FAST=1 eatmydata uv run …`; `pytest_long`: `eatmydata uv run …`.
- The build phase counts toward the 7.5 minutes; only the device lock wait is left out. A rebase over widely included headers recompiles ~100 TUs and relinks ~80 test executables (~40 s quiet). The ccache is shared by every checkout (`TTIOM_CCACHE_SIZE`), and the links use mold when it is installed.
- The Quickcheck writes the load and I/O pressure at its start (first line of `build/quickcheck.log`) and at its end (its summary line); the start readings judge whether the machine was quiet, the end ones include the run's own I/O (up to ~3.3).

### Too slow means fixed now

A test is too slow when it is over 10 s in the default set without a recorded reason, when an entry is over its budget, or a label on a quiet machine, when it hits its TIMEOUT, when the Quickcheck takes over 7.5 minutes, or when a device job holds the device over 22.5 minutes. Whoever finds it acts on it at once:

- in the current Issue when the test is in its scope;
- otherwise captured as `.csw/docs/workflows/capture-issue.md` § Failing tests says, with the key `test:slow:<ctest name>[/<case>]` (the case exactly as `build/quickcheck-times.tsv` names it), or `test:slow:label:<label>` for a label over its budget, Priority `F0` when it breaks the Quickcheck limit, a TIMEOUT or the device-hold limit, else `F1`. The captured Issue makes the test faster, or opt-in with a fast default test of its crucial aspects.

**Under load.** A time over a threshold counts at any load. A test over its threshold while the machine is not quiet is still made faster when that keeps its coverage; "it would pass on a quiet machine" is not a reason to leave it. The same holds for an entry and the Quickcheck limit. A label is over its budget only on a quiet machine: under load, its entries and cases and the Quickcheck limit hold it. Exception: a Quickcheck during a bulk write or copy to a test disk (§ Recorded exceptions) is repeated on a quiet machine, not captured.

- The finder fixes or captures it, giving the time with its load and I/O pressure. It does not re-time it before the capture.
- The captured Issue times it on a quiet machine first. It waits up to 60 minutes for one, touching the Claim; otherwise it uses its quietest runs and gives their load and I/O pressure.
- It may end with that measurement alone only when that time is within the threshold and no faster version keeps the coverage. It then leaves a one-line reason at the test's registration or in the test, with both times and the Issue. That is a recorded reason: a later time over the threshold while the machine is not quiet does not capture the case again; one on a quiet machine does.
- A case already in the scope of an open `test:slow:` Issue is named in the report, not captured again.

Planners budget the test time a change adds (`plan.md` § Verification), verifiers report the tests over these thresholds (from `build/quickcheck-times.tsv` and the per-entry logs), and reviewers raise them as findings (`docs/REVIEW.md` § Tests).

### Recorded exceptions

Entries over a rule, each with its reason. One is not "too slow" while a quiet rerun stays within 1.2 × its recorded time.

| Entry | Over | Recorded time | Why, and its fast default check |
|---|---|---|---|
| `dense_blocks` | the ×2 rule (two parts' cases, ≤ 90 s) | 71.6 s (× 2 = 143 s) | each case is one path the parts' Specs keep (chunks after open, the indexer's real top-512, golden and synthetic candidates, the HEAD cases). More recent runs: 25.1 s |
| `dense_stack` | the ×2 rule | 107 s (× 2 = 214 s) | every eager step of the 40 layers takes ~3 s and the open uploads all layers; `forced` and `per-layer` at 0 and 20 run only in `dense_stack_full`. More recent quiet Quickcheck runs: 24.4 s |
| `dense_sessions` | case over 10 s | ≈ 20 s; the entry ≈ 24 s | the opens at 4 and 32 Sessions are two configurations and each check needs the whole stack; the cases share the uploaded weights. TIMEOUT 300 |
| `batch_repro` | device hold | 1820 s | three engines in sequence, one Epic criterion per entry. Opt-in, run with `scripts/device-run --device --ram --timeout 21600`. Fast check: `host_engine_batch`'s repro body |
| `batch_repro_capped` | device hold | 1355 s | four engines at a 64 GB cap, 32 Sessions and streamed chunks at minimum shape. Opt-in, same command. Fast check: `host_engine_batch`'s "batch_repro_capped's body on the fake" |
| `batch_bench`, `batch_quality` | device hold | 1768 s, 1387 s | three engines each, one report per entry. Opt-in, ctest TIMEOUT 3600. Fast check: `python/tests/eval/test_batch.py` |
| `engine_128k` | device hold | 1718 s | one request's ≥ 130,000-token prefill in one process; it cannot be split. Opt-in, run alone with `scripts/device-run --device --ram --timeout 21600`, only when no other device work is in flight. Fast checks: `host_engine_passkey`, `host_engine_requests`' 131,056-token case |

A Quickcheck started while a bulk write or copy saturates a test disk (I/O `full avg60` ≥ 25) is outside the 7.5-minute limit and the entry budgets: it is repeated on a quiet machine.

### Which language

- Tests of the C++ engine are C++ doctest tests, run by ctest, against the golden data where they need reference values (`docs/REFDATA.md` § Golden first). A Python test never stands in for an engine test.
- A Python oracle may write a committed C++ fixture or expected values; a fast default `--check` entry proves the committed file still matches it (`placement_oracle`, `host_tokenizer_*`, `loader_fixtures*`).
- A Python test runs by default only if it checks code a typical engine change can break, or code whose output the engine reads, and within the thresholds above: the converter (`python/tests/convert/`), the data the engine or placement reads (the REF dump format, the shipped Usage Profile and routing traces), the clients that read the engine's output (quality's CLI, compare, ids, rows and texts), the scripts and the test infrastructure (device-run's locks and reset, `ttiom_add_test()`, the markers, the paths), and the fixture checks. Every other Python test is `long`: REF's and quality's oracle tests, which a typical engine change cannot break. The Issues that change that code run them as focused tests and in `plan.md` § Verification.

## Test disk writes

Parallel agents run the Quickcheck many times an hour, and every byte a test writes goes to the shared disks or to tmpfs, which takes RAM (no swap on this machine). So the default tests write megabytes, not gigabytes, and a test that cannot is opt-in or made smaller at once.

**What counts:** `write_bytes` of `/proc/<pid>/io`: the bytes a test's processes dirty in the page cache. It counts subprocesses (once reaped), threads, `mmap` writes and files removed before they reach the disk; a sparse file counts only the blocks written. It does not count tmpfs, nor the workers of a killed process. A shared fixture (session, package, module, class) is a case of its own (`<file>::<fixture> (fixture)`), held to the thresholds below, and the item that sets it up is judged on its own bytes. Share such a fixture rather than copy it per test.

**On tmpfs**, which `write_bytes` leaves out, the conftest also gives each pytest item and shared fixture a line `<case> (tmpfs)`: the blocks it holds under pytest's base temp directory and `TMPDIR` when its call ends or its setup ends. A case's disk and tmpfs bytes together are held to the thresholds, and the run budget counts both.

Writes to the device, `TTIOM_MODEL_DIR`, `TTIOM_DATA_DIR` and committed fixtures are counted separately by the Issues that write them; no default test writes to any of them.

| Bytes per test case | Rule |
|---|---|
| ≤ 8 MiB | the norm |
| 8–64 MiB | made smaller where possible (smaller synthetic shapes; sparse files and sparse copies (`ttiom.convert.testing.copy_sparse`) where the format allows; one shared copy, a test's own directory hard-linking the shared, read-only large files and copying only the one it changes, as `convert/test_verify.py`'s `copy` and `test_model_dir.cpp`'s `ModelCopy` do; in-memory buffers). If it cannot be, it stays in the default set only with a one-line reason in the test, and only within the run budget |
| > 64 MiB | opt-in (`long` or `model`) |

**Budget of the default set:** one Quickcheck's tests write ≤ 768 MiB in all, disk and tmpfs together, not counting the categories below. A warm run writes ~716 MiB. The floor is the Pack's 16 MiB data offset, which each default test that writes a Pack header writes at least once, and the four full mini builds (~53 MiB each) of `convert/test_build.py`.

These are counted on lines of their own, outside the cases and the run budget:

| What | Line | Budget |
|---|---|---|
| tt-metal's kernel cache (`$TT_METAL_CACHE/tt-metal-cache`, else `~/.cache/tt-metal-cache`), written only when a kernel is compiled or relinked; measured by the files changed during an entry that holds the device lock | `(tt-metal cache)`, a device case's share `<case> (tt-metal cache)` | 512 MiB a run (0 when warm) |
| tt-metal's logs (`$TT_METAL_LOGS_PATH/generated/`), rewritten by every device process and needed for triage (`docs/DEBUGGING.md`) | `(tt-metal logs)`, a device case's share `<case> (tt-metal logs)` | 64 MiB a run (~14 MiB today): a cap against a logger left on |
| A cold kernel compile's temporaries in `$TMPDIR` | `<case> (kernel compile)` | not judged |
| Generated inputs (below) | `(generated)`, `<name> (generated)` | 2 GiB a run that writes them all (~1.9 GiB today) |

Estimates are toward the test: when one file is truncated by several opens, only what the last left is taken out. A file of the kernel cache rewritten in place, in a directory that got no new entry, counts as the entry's or the case's own bytes.

**Generated inputs are written once per machine, not per run.** A deterministic input that many tests read goes into one cache that every checkout and build tree shares, `$TTIOM_TMP_DIR/ttiom-cache/<name>-<key>`:

- a ctest entry that generates a directory for other tests (a `FIXTURES_SETUP`: `loader_fixtures`, `cache_fixtures`, `placement_oracle`, `convert_mini_dir`) is registered with `ttiom_add_test(... OUTPUT <dir> INPUTS <path>...)`. The key is the SHA-256 of the command and the inputs' contents; `<dir>` becomes a symlink to the cache entry, and the guard runs the command only when the entry is missing. The inputs are the generator's own files and what it reads, and `TTIOM_PYTHON_INPUTS` when it imports ttiom. A generated input over 64 MiB says why at its registration;
- a pytest session fixture of that kind uses `cached_dir(name, write, inputs)` (`python/tests/conftest.py`): the same cache entry, keyed on the inputs and on the file that defines `write`. A test reads its files in place or through symlinks, and copies only what it changes.

An entry's files are read only. Each use touches `<name>-<key>.used`; writing a name's new entry removes that name's entries unused for 24 h. `scripts/clean-tmp` leaves the cache alone. Only a deterministic output whose every input is in the key qualifies. A test of the writer itself (its determinism, its size) still writes.

**A fresh `python/.venv`'s bytecode** is not a test's bytes: the Quickcheck's `bytecode` step writes it once before the tests, outside their count. A test that imports a heavy module that collection does not import adds that import to the step (`scripts/quickcheck`).

**Opt-in tests** state their bytes in the comment at their registration, next to their run command, and those writing gigabytes remove their files when done or share one copy per session.

### Measuring writes

- After `scripts/quickcheck`: `build/quickcheck-writes.tsv`, one line `<bytes>\t<ctest name>\t<case>` for each case, with the suffixes above, and one with case `-` for each ctest entry (all its processes, on disk). On a pass the Quickcheck prints `scripts/test-writes`' report: the cases over 8 MiB, the 5 largest entries, the generated inputs, tt-metal's cache and logs, the kernel compiles, the entries whose estimates exceeded their guard line (clamped at 0), and the run total; `OVER BUDGET` and `OVER THE 64 MiB OPT-IN LIMIT` mark violations. The exit code does not change.
- Any other run writes the same lines with `TTIOM_TEST_WRITES=<file>` set; `scripts/test-writes <file>` prints the same report, `sort -rn <file> | head` the largest lines. One pytest file: `set -a; . .cswd/machine.env; set +a; TTIOM_TEST_WRITES=$TMPDIR/w.tsv uv run --project python pytest <file>`.
- The fullcheck steps with tests write `build-fullcheck/<step>-writes.tsv` and end their log with the report.

### Too many bytes means fixed now

A test writes too much when a default case is over 8 MiB without a recorded reason, over 64 MiB at all, when a default run is over 768 MiB, or when a category above is over its budget. As for time (§ Too slow means fixed now), whoever finds it fixes it in the current Issue when in its scope, otherwise captures it (`.csw/docs/workflows/capture-issue.md` § Failing tests) with the key `test:writes:<ctest name>[/<case>]` (the case as `build/quickcheck-writes.tsv` names it), `test:writes:run` for a Quickcheck over its budget, `test:writes:generated` for generated inputs, or `test:writes:<ctest name>/(tt-metal cache)` or `(tt-metal logs)` (`F1`). Priority `F0` when the case alone puts the run over 768 MiB, else `F1`. The captured Issue makes the test smaller, or opt-in with a fast default test of its crucial aspects. A case already in the scope of an open `test:writes:` Issue is named in the report, not captured again.

Planners budget the bytes a change adds next to its time, verifiers report the cases over these thresholds, and reviewers raise them as findings (`docs/REVIEW.md` § Tests).

## Test temp files

Every checkout's test runs keep their temp files in a directory of its own, `$TTIOM_TMP_DIR/<checkout dir name>/`, so that one command removes them all and nothing else:

- `scripts/lib/machine.sh`, `scripts/device-run` and the pytest conftests (`ttiom.paths.apply_tmp_dir()`) create it and make it `TMPDIR`: pytest's base temp directories (`pytest.ini`: a passing run's are removed, and of failing runs the last 3 keep their failed tests' directories), Python's `tempfile`, `mktemp`, the C++ tests' `temp_directory_path()`, uv's locks, and OpenMPI's session directory (`OMPI_MCA_btl_sm_backing_directory` too, so its shared-memory segments stay out of `/dev/shm`).
- **tmpfs for the `pytest_host*` entries:** they set `TTIOM_TMP_FAST=1`, and with `TTIOM_TEST_TMP_DIR` set use `$TTIOM_TEST_TMP_DIR/<checkout dir name>/` instead, so that a job on the shared disk does not slow their syncs and O_DIRECT reads. Everything else stays on `TTIOM_TMP_DIR`. tmpfs accepts O_DIRECT but not its alignment rule: `python/tests/convert/test_direct_read.py` keeps that covered on disk.
  - **It takes RAM** (no swap): ~1.3 GB while the four entries run, 0 after a passing session. A failed or killed session keeps its directory (up to ~1.3 GB) until the checkout's next `pytest_host*` run, `scripts/clean-tmp` or a reboot.
- **Cleanup:** a Worker removes its checkout's directories with `scripts/clean-tmp`, run in its Worktree, after its Issue is merged (after `cswctl status <id> done`), canceled or failed for good, before `cswctl cleanup`. A failed Issue kept for investigation keeps its files. A Worker runs it in any scratch worktree it made, before removing it.
- **Never in use, never another's:** the script removes only its own checkout's directories, and nothing while a process has its working directory, an open file or a mapping there: it lists those processes and exits 75, and never kills them. It refuses the main checkout's directory. The rest of `TTIOM_TMP_DIR` and `/dev/shm` is the user's.
- **The generated-input cache** `$TTIOM_TMP_DIR/ttiom-cache/` is the machine's (§ Test disk writes); `clean-tmp` leaves it alone, and removing it by hand is safe while no test runs.
- **Semaphores:** a test that kills a process using a spawn or forkserver pool gives its named semaphores (`/dev/shm/sem.mp-*`) a prefix of its own and unlinks them itself, as `python/tests/convert/test_build.py` § SIGKILL does.
- **Sockets:** an AF_UNIX address holds 107 bytes, too few for the forkserver's default listener under a long checkout name, so `python/tests/convert/forked.py` binds it through `/tmp/ttiom-mp-<random>`, a link into the checkout's temp dir. A killed session can leave a dangling, harmless link there.

## Manual checks

The slower checks below are run by hand: from time to time, before a release, after changes to concurrency or memory ownership, or when an Issue's `plan.md` recommends them under `## Manual checks`.

`scripts/fullcheck [STEP...]` runs them, all steps when none are given; `--list` lists them. Each step builds in its own directory under `build-fullcheck/` (`static` and `watcher` use `build/`) and logs to `build-fullcheck/<step>.log`. The steps with tests run them through `scripts/device-run`: the `host` tests in one job without the device lock (`--timeout 2700`), then each `device` test in a job of its own (`--device --timeout 1350`), each job waiting for its lock up to `TTIOM_DEVICE_WAIT` (default 600 s). device-run resets the device after a failed device job.

`full` has no outer device-run: its build is configured with `-DTTIOM_TEST_TAKE_LOCKS=ON`, so each test that declares locks takes them through its own `device-run`, waiting up to `TTIOM_TEST_LOCK_WAIT` (default 300 s; a lock busy for longer fails that test), and a failing device test gets its own reset. Run it while nothing else is on the device. The run ends with a table of step, result, time and log, and exits non-zero if any step failed.

| Step | Time | Catches | Recommend after |
|---|---|---|---|
| `static` | ~9 min (~17 on a loaded machine) | cppcheck and clang-tidy findings | any C++ change |
| `asan` | ~1 min | out-of-bounds and use-after-free accesses, leaks, undefined behaviour | memory ownership, buffers, indexing |
| `tsan` | ~20 min (plus the TSan build when cold) | data races in our code | threads, atomics, the thread pool |
| `memcheck` | ~30 min | uninitialised reads and leaks, without recompiling with sanitizers | memory ownership, when ASan is not enough |
| `watcher` | ~1 min | device faults: bad NoC transactions, circular-buffer overflows, kernel asserts | device kernels and ops |
| `clang` | ~1 min | warnings from a second compiler (clang-20, `-Wall -Wextra -Werror`) | any C++ change |
| `full` | ~2.5 h; up to ~9 h when other Workers hold the locks long | every test, including labels `model` and `long`, each with its own locks | before a release; model-path changes; new tt-metal packages |

Don't commit or rebase in a tree while its `scripts/fullcheck` runs: the build records HEAD when it starts, and `host_engine_config` "the config event" then fails ("HEAD moved after the build; rebuild").

**REF against the golden sets** (`python/tests/ref/test_golden_real.py`, `docs/REFDATA.md` § Accuracy assessment) is in no ctest entry, so `full` leaves it out: ~6.2 h of REF on the CPU, which publishes a report per commit. Run one group at a time, from a clean commit: `scripts/device-run --ram --timeout 129600 -- uv run --project python pytest -m model -s python/tests/ref/test_golden_real.py -k <per_layer|chain|forced|free>`.

### Reading the results

- **`static`:** `file:line: error: … [check-name]`. Fix the code; if the check is wrong for that line, silence it there with `// NOLINT(check-name)` and the reason.
- **`asan`:** the report names the error kind, the access stack, and the allocation and free stacks; fix at the first frame in our code. UBSan errors stop the test (`-fno-sanitize-recover=all`).
- **`tsan`:** `WARNING: ThreadSanitizer: data race` with both stacks. tt-metal's internals are suppressed, so a report that names our code is real. The build scales the tests' TIMEOUTs by 3.
- **`memcheck`:** runs all tests but `model` and `long` under valgrind, with the TIMEOUTs scaled by 20. The wrapper goes before this project's test executables only, so pytest runs without it. Each process writes `build-fullcheck/memcheck/valgrind.<pid>.log`; the step's log lists each one's `Command:` and `ERROR SUMMARY:`, and then the logs with errors. For uninitialised values, look at "Uninitialised value was created by".
- **`watcher`:** search the log for `Watcher detected`; `docs/DEBUGGING.md` § Watcher explains the dumps.
- **`clang`:** compiler errors and warnings in the log, as usual.
- **`full`:** like the Quickcheck. `model` tests need the model files. The two profile pytests take the ram and gpu locks per job; each waits up to 3600 s, then skips with a note in the `-rs` summary. `pytest_model`'s and `pytest_model_ram`'s `-rs` summaries list the skipped pytests and why. `build-fullcheck/full.junit.xml` has each test's time and output.

More on each tool: `docs/DEBUGGING.md`.

### Suppressions

`scripts/sanitizers/{lsan,tsan,valgrind}.supp` hide reports from code we don't own (OpenMPI's leaks, tt-metal's uninstrumented threads). Add an entry only for such code, with a comment saying why; never suppress a report from our own code.
