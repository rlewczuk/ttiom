# Manual checks

`scripts/quickcheck` runs in every Verification and stays under 5 minutes. The slower checks below are run by hand: from time to time, before a release, after changes to concurrency or memory ownership, or when an Issue's `plan.md` recommends them under `## Manual checks`.

One command runs them: `scripts/fullcheck [STEP...]`, all steps when none are given; `scripts/fullcheck --list` lists them. Each step builds in its own directory under `build-fullcheck/` (`static`, `watcher` and `full` use `build/`) and logs to `build-fullcheck/<step>.log`. The steps with tests run them through `scripts/device-run --device --timeout 1800 -- ctest …` (`full`: `--device --ram --timeout 7200`), so device-run takes the locks for that step's tests and resets the device if they fail; its `device-run:` messages are in the step's log. The run ends with a table of step, result, time and log, and exits non-zero if any step failed.

| Step | Time | Catches | Recommend after |
|---|---|---|---|
| `static` | ~10 s | cppcheck and clang-tidy findings (bug-prone patterns, performance, the clang static analyzer) | any C++ change |
| `asan` | ~1 min | out-of-bounds and use-after-free accesses, leaks, undefined behaviour in our code | memory ownership, buffers, indexing |
| `tsan` | ~1 min | data races in our code | threads, atomics, the thread pool |
| `memcheck` | ~4 min | uninitialised reads and leaks, without recompiling with sanitizers | memory ownership, when ASan is not enough |
| `watcher` | ~1 min | device faults: bad NoC transactions, circular-buffer overflows, kernel asserts | device kernels and ops |
| `clang` | ~1 min | warnings from a second compiler (clang-20, `-Wall -Wextra -Werror`) | any C++ change |
| `full` | up to 2 h | every test, including label `model` (device and RAM locks) | before a release; model-path changes |

## Reading the results

- **`static`:** `file:line: error: … [check-name]`. Fix the code; if the check is wrong for that line, silence it there with `// NOLINT(check-name)` and the reason.
- **`asan`:** the report names the error kind, the access stack, and the allocation and free stacks; fix at the first frame in our code. UBSan errors stop the test (`-fno-sanitize-recover=all`).
- **`tsan`:** `WARNING: ThreadSanitizer: data race` with both stacks. tt-metal's internals are suppressed, so a report that names our code is real.
- **`memcheck`:** ctest runs the tests (all but `model`) with `TTIOM_TEST_WRAPPER` set to the valgrind command, in a build configured with `TTIOM_TEST_TIMEOUT_FACTOR=20`. The test guard puts the wrapper before this project's test executables only, so pytest runs without it. Each process writes `build-fullcheck/memcheck/valgrind.<pid>.log`; the step's log lists each one's `Command:` and `ERROR SUMMARY:` lines, and then the logs with errors. For uninitialised values, look at "Uninitialised value was created by".
- **`watcher`:** search the log for `Watcher detected`; `docs/DEBUGGING.md` § Watcher explains the dumps.
- **`clang`:** compiler errors and warnings in the log, as usual.
- **`full`:** like the Quickcheck. `model` tests need the model files, which their own Issues set up.

More on each tool: `docs/DEBUGGING.md`.

## Suppressions

`scripts/sanitizers/{lsan,tsan,valgrind}.supp` hide reports from code we don't own (OpenMPI's leaks, tt-metal's uninstrumented threads). Add an entry only for such code, with a comment saying why; never suppress a report from our own code.
