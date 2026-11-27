# ttiom: agent instructions

ttiom is a C++20 inference engine for DeepSeek-V4.1-Flash on one Tenstorrent Blackhole card and a Zen 5 CPU. It is in early development: `build/ttiom` is the JSONL engine process (`app/main.cpp`, `src/engine/`), serving requests on the device (`src/engine/device_backend.cpp`) or with `--fake-backend`. `README.md` is for humans; this file is for agents.

## Never

- Never run `claude` or any other agent CLI from the shell. Use your harness's sub-agents.
- Never open the device except through `scripts/device-run --device` (below): it takes the device lock, applies a timeout and resets the device after a failure. Never leave the device hung.
- Never build or install the tt-metal packages; ask the user (README § tt-metal changes).

## Layout

- `include/ttiom/`, `src/`: the library; `src/ops/<name>/`: a ttiom device op with its `kernels/`, compiled into the library as source text (`docs/architecture.md` § 1.4); `src/devexp/`: `HotExpertFfn`, the Hot Experts' FFN over the Expert Cache's Coded Form slot tensors on `ttiom::ops::mxfp4_matmul`, with its host pick tables in `tables.hpp`. `src/placement/` is a separate host-only library, `ttiom_placement` (the Placement Policy, Usage Profile and routing trace; it links nothing but nlohmann json); its golden tests replay the scenarios that `test/placement/strata_oracle.py` writes. `src/grammar/` is `ttiom_grammar` (namespace `ttiom::grammar`, `include/ttiom/grammar/`), the constrained-decoding grammar library: host only, C++ std only; its tests are in `test/grammar/`. `src/protocol/` is `ttiom_protocol` (protocol 4's types, parsing and serialization, `docs/ENGINE-JSONL.md`; nlohmann json only), shared by the engine and the server; its tests are in `test/protocol/`, its golden lines in `test/data/protocol/`. `src/chat/` is `ttiom_chat` (namespace `ttiom::chat`, `include/ttiom/chat/`), the server's chat side: the C++ port of DeepSeek's chat template, rendering a chat into a `parts` prompt, `OutputParser`, which turns the engine's `token` events into reasoning, content and tool-call events, and `output_grammar`, which turns an `OutputConstraint` (reasoning, JSON Schema content, DSML tool calls) into a grammar (`docs/ENGINE-JSONL.md` § Grammars); host only, linking `ttiom_protocol` and nlohmann json only; its tests are in `test/chat/` (`test_chat` also links `ttiom_grammar`, to match the built grammars), with `encoding_oracle.py`, `parser_oracle.py` and `grammar_oracle.py` writing the oracle cases in `test/data/chat/`. `src/server/` is `ttiom_server`, the OpenAI-compatible server's library (namespace `ttiom::server`, headers next to the sources as `"server/<name>.hpp"`): host only, linking `ttiom_protocol`, `ttiom_chat`, nlohmann json, OpenSSL and zlib, never libttiom or tt-metal. `app/`: the executables, `app/main.cpp` → `build/ttiom` and `app/server_main.cpp` → `build/ttiom-server`. `test/`: doctest tests, run by ctest; `test/ops/`: the device ops' tests; `test/server/`: the server's tests (`test_server`), `TestClient` (`test_client.hpp`, the raw-bytes HTTP client of every end-to-end server test) with the in-process `Server` fixture (`http_fixture.hpp`), and, later, the fake engine; `test/support/`: `ttiom_test_main` (doctest's main and `require_path`) and `ref_dump.hpp`, the reader of REF's dump files; `test/support/dense/`: `ttiom_dense_testkit` (namespace `ttiom::test::dense`), the dense tests' host support: REF's metrics and tie rule, the golden readers by position, the `dense-*` selections and REF's report numbers; `test/support/devexp/`: `ttiom_devexp_testkit` (namespace `ttiom::test::devexp`), the host fp32 emulation of the Hot Experts' FFN on slot pages and the host port of `act_quant`, for DEVEXP's and MOE's tests, and the host decode and writer of Coded Form pages, for `mxfp4_matmul`'s; `test/data/`: committed test data.
- `cmake/`: the path options (`TtiomOptions.cmake`), `ttiom_add_test()` (`TtiomTest.cmake`) and its test guard, `ttiom_embed_kernels()` (`TtiomOps.cmake`), which compiles an op's `kernels/` into the library. `CMakePresets.json`: the `default` presets and the test presets `host`, `device`, `model`, `long`.
- `third_party/`: vendored single-file libraries, unchanged but for a source line on top (`THIRD_PARTY_NOTICES.md`), outside the style checks.
- `python/`: the uv project (package `ttiom`, tests in `python/tests/`).
- `tools/golden/`: the golden capture tool, its own uv project with CUDA torch, run through `scripts/golden` (`docs/REFDATA.md`).
- `scripts/`: `quickcheck`, `fullcheck`, `device-run` (locks, timeout and reset for the shared machine), `clean-tmp` (a checkout's test temp files), `check-style`; `lib/machine.sh` is shared by quickcheck and fullcheck. `docs/`: the docs listed at the end.
- Work is tracked as CSW Issues in `.cswd/` (git-ignored); the workflows are in `.csw/docs/WORKFLOWS.md`.

## Environment

- Machine values are in `.cswd/machine.env` (git-ignored, also reachable from every Worktree through its `.cswd` link). The scripts read it. Load it into your own shell with `set -a; . .cswd/machine.env; set +a`. Variables already set in the environment win.
- Temp files: `TTIOM_TMP_DIR` (machine.env) is the large-disk temp directory; the scripts and the pytest conftests make `$TTIOM_TMP_DIR/<checkout dir name>` the `TMPDIR`, so test temp files stay off `/` and each checkout's are in one directory. The ctest `pytest_host*` entries (`pytest_host`, `pytest_host_convert`, `pytest_host_eval`, `pytest_host_ref`) use `$TTIOM_TEST_TMP_DIR/<checkout dir name>` instead (machine.env; tmpfs, so it takes RAM), and `scripts/clean-tmp` removes that one too.
- Machine facts (locks, reset, hardware, tool locations) are in `.cswd/machine.md`.
- tt-metal (TT-Metalium, TTNN): the installed RelWithDebInfo `.deb` packages (Tracy on), built from the branch `ttiom/main` (670c211f1e), are what ttiom builds against; CMake finds them without a prefix path. `TT_METAL_HOME` is the installed root (`/usr/libexec/tt-metalium`). The source checkout `$TT_METAL_SRC` is the reference for how tt-metal behaves; never build ttiom against it. Each tt-metal fix is on its own branch `ttiom/<slug>`, cut from upstream and kept after its merge, so it can be submitted upstream alone; `ttiom/main` groups them (README § tt-metal changes).

## Build and test

- **Labels:** every ctest test has one: `host` (no device, under ~16 GB of RAM, no model files), `device` (opens the device, fixture-sized), `model` (the full model) or `long` (opt-in: too long for the default set). Register tests with `ttiom_add_test()`; see its header.
- **Test duration** (full rules: `docs/TESTING_MANUAL.md` § Test duration): the default tests (`host`, `device`, pytest without `long`/`model`) stay fast.
  - A test case over 10 s needs a one-line reason at its registration or in the test; over 22.5 min it is opt-in only (`long` or `model`), with its run command at its registration. Budgets (the labels' on a quiet machine): a ctest entry ≤ 90 s, the Quickcheck's `host` tests ≤ 225 s and `device` tests ≤ 240 s, one device job ≤ 22.5 min (preferably under 7.5).
  - The thresholds are for a quiet machine (1-minute load under the physical core count, 16 here, and `/proc/pressure/io` `full avg60` under 5, i.e. idle disks), but a time over one (except a label's) counts at any load and is given with its load and I/O pressure: a test over its threshold under load is still made faster when that keeps its coverage, or, when no faster version keeps it, carries a one-line reason with its quiet and loaded times.
  - A test found too slow, by any Worker or check, is fixed in the current Issue when it is in scope, otherwise captured at once (key `test:slow:<ctest name>[/<case>]`, or `test:slow:label:<label>`).
  - A test made opt-in leaves a fast default test of its crucial aspects. Every caught regression, direct or indirect, gets its own regression test.
- **Test disk writes** (full rules: `docs/TESTING_MANUAL.md` § Test disk writes): a default test case writes ≤ 8 MiB (8–64 MiB only with a one-line reason in the test; over 64 MiB it is opt-in), one Quickcheck's tests ≤ 768 MiB in all, disk and tmpfs; generated inputs (written once per machine into `$TTIOM_TMP_DIR/ttiom-cache`) ≤ 2 GiB in a cold run, tt-metal's kernel-cache writes ≤ 512 MiB a run and its `generated/` logs ≤ 64 MiB, each on lines of their own, as are a cold kernel compile's temporaries (not judged); an opt-in test states its bytes at its registration. Counted as `write_bytes` per case and per entry, and on tmpfs as the blocks held, in `build/quickcheck-writes.tsv` (`TTIOM_TEST_WRITES=<file>` for any other run; `scripts/test-writes <file>`).
  - Too many bytes is fixed in the current Issue when in scope, otherwise captured at once (key `test:writes:<ctest name>[/<case>]`, or `test:writes:run`).
- **Quickcheck** (one command, under 7.5 minutes; Verification and Recheck run it): `scripts/quickcheck`.
  - It runs `scripts/check-style`, configures `build/` from the `default` preset on first use (with ccache, its settings in the launcher, so a plain `cmake --build build` compiles the same, and the cache's `max_size` from `TTIOM_CCACHE_SIZE` in `.cswd/machine.env`; linking with mold when it is installed), builds, then runs the `host` tests (in parallel, `ctest -j ${TTIOM_QUICKCHECK_JOBS:-4}`) and the `device` tests (one at a time) through `scripts/device-run`; only the device tests take the device lock.
  - It prints one summary line (phase times, and the 1-minute load and the I/O pressure at start and end), preceded on a pass by the test cases over 10 s and the writes report (cases over 8 MiB, largest entries, generated inputs, tt-metal's cache and logs, kernel compiles, entries clamped at 0, disk + tmpfs total); the full log is `build/quickcheck.log`, the time of every test case `build/quickcheck-times.tsv`, its bytes written `build/quickcheck-writes.tsv`; a device reset between device tests is listed before the summary line ("quickcheck: device hung after …"). Exit codes are listed in the script header.
- **Device jobs:** `scripts/device-run --device --timeout <s> -- <cmd>`; add `--ram` for jobs over ~16 GB of RAM. `scripts/device-run --help` lists its options and exit codes; 75 means a lock stayed busy, so touch your Claim and retry. The lock wait is `--wait S`, else `TTIOM_DEVICE_WAIT` (from `.cswd/machine.env` or the environment, which wins), else 600 s; it is also the wait of the Quickcheck's and fullcheck's jobs.
- **Focused tests** while developing (one per TDD cycle, never the whole Quickcheck):
  - `scripts/quickcheck -R '<ctest regex>'`;
  - one doctest case: `cmake --build build && scripts/device-run --device --timeout 450 -- build/test/<exe> --test-case='<name>'`;
  - Python tests: `set -a; . .cswd/machine.env; set +a; uv run --project python pytest python/tests/<file>` (machine.env puts the temp files on the large disk); without `-m` it leaves out the `model` and `long` tests (select them with `-m model`, `-m long` or by node ID, `docs/TESTING_MANUAL.md` § Opt-in tests); tests marked `device` are skipped unless run under `scripts/device-run --device`.

  Tests that never open the device need no lock.
- **Test temp files** (`docs/TESTING_MANUAL.md` § Test temp files): after your Issue is merged (`status done`), canceled or failed for good, run `scripts/clean-tmp` in its Worktree before `cswctl cleanup`; run it also in any scratch worktree you made (the verifier's tip worktree, the Epic closer's), before removing it. It removes only this checkout's temp directories (under `TTIOM_TMP_DIR` and `TTIOM_TEST_TMP_DIR`), and nothing while a process uses them (exit 75: report it, never kill). Never remove another checkout's temp files, or the main checkout's, or anything in `/dev/shm` but your checkout's directory under `TTIOM_TEST_TMP_DIR`, through `clean-tmp`.
- **Style:** `scripts/check-style` (clang-format and ruff); `scripts/check-style --fix` rewrites the files.
- **Slow manual checks** (full suite, sanitizers, valgrind, watcher, static analysis): `scripts/fullcheck`; see `docs/TESTING_MANUAL.md`.
- **The device can hang.** device-run resets the device after any failed `--device` job, so a hung job is ended by its timeout (or by killing it) and the device is reset. Inside one job of many device tests (the Quickcheck's), a failed device test leaves `$TTIOM_LOCK_DIR/device.suspect`, and the next device test first runs `ttiom_device_probe` and resets the device when it is hung, so one hang fails only its own test (`cmake/ttiom-test-guard.sh`). A reset by hand: `scripts/device-run --device --timeout 300 -- "$TTIOM_DEVICE_RESET"`.
- **Log location.** Set `TT_METAL_LOGS_PATH` (the scripts set it to the build directory); otherwise tt-metal writes `generated/` into the current directory.

## Conventions

- C++20 and CMake; follow the style of the surrounding code.
- Test through public interfaces at agreed seams, with expected values from an independent source (skill `tdd`).
- Tests of the C++ engine are C++ doctest tests, against the golden data where they need reference values (`docs/REFDATA.md` § Golden first). Python tests check the Python tools (converter, REF, quality), the oracles that write C++ fixtures, and the scripts.
- Keep host logic separable from device calls, so that most behaviour is testable on the host.

## Planning

- Every ttiom custom TTNN device op (a device operation with its own kernels, `docs/architecture.md` § 1.4) is an Issue of its own, named `OP-<NAME>`. It delivers `src/ops/<name>/` and `ttiom::ops::<function>`, with its own tests. Planning gives each op it needs such an Issue, and the Issues that call the op depend on it.
- A Worker that finds it needs an op no Issue plans captures `OP-<NAME>` under its nearest Epic (`.csw/docs/workflows/capture-issue.md`) and does not write the op in its own Issue.
- Composite TTNN ops (sequences of existing TTNN ops) are not custom ops.

## Documentation

- Keep docs essential: the main components, key decisions and conventions, the things an agent cannot quickly get from the code.
- Never add changelog-style text, per-symbol documentation, or sections that only describe what a change did. Update the docs a change makes wrong.
- Comment only what the code cannot say (why, invariants, units); most code should explain itself.
- Terms are in `GLOSSARY.md` and decisions in `docs/adr/`.

## Docs

- `docs/DEBUGGING.md`: debugging, tracing and profiling tools for host and device, how to read their output, and the index of Tenstorrent skills.
- `docs/TESTING_MANUAL.md`: the test-duration rules (thresholds, budgets, opt-in tests, which language), the test disk-write rules (budgets, measuring), the test temp files and their cleanup, and the manual slow checks behind `scripts/fullcheck`.
- `docs/REVIEW.md`: the project's review checklist.
- `docs/PERF.md`: measuring the engine's speed: the per-component breakdown (running it, its attribution rules, reading the table, the baseline) and the committed speed-measuring tools (e.g. `hostexp_bench`, the Cold Experts' CPU kernels; `segment_profile`, the decode segments under the device profiler; `opbench`, one op's configurations as trace replays): how to run them, how to read their output, and the recorded results.
- `docs/BENCHMARKS.md`: every benchmark run of 005-SSD-STREAMING/FINAL-BENCH, one row each (generated from its run dirs), behind `docs/PERF.md` § SSD-Streaming matrix.
- `docs/engine.md`: the engine process: command line, every config key with its default and reader, score requests and generation, startup and shutdown.
- `docs/EXPERT-PLACEMENT.md`: where Routed Experts live (Expert Cache, Host Cache, disk), how they move between the tiers, and how the defaults per hardware config are chosen.
- `docs/SERVER.md`: `build/ttiom-server`, the OpenAI-compatible server: building and running, the config for this machine (under device-run) and for production, every config key, the endpoints and their fields, generation rules, errors, scheduling and keep-alives, TLS and API keys, logs, health and supervision, client configs (opencode, omp, the openai SDK, curl), troubleshooting and limits.
- `docs/ENGINE-JSONL.md`: the engine's JSONL protocol 4, the contract with its drivers (EVAL's client, `build/ttiom-server`): requests, prompts, grammars, admission and cancel, stdout and stderr events, error and exit codes, lifecycle, the rules a driver follows, the Prompt Cache fields and commands, an example session.
- `docs/REFDATA.md`: the golden data from DeepSeek's code on the RTX 5090: layout, provenance, reading, recapture, the sets, the golden-first testing policy and device bounds.
