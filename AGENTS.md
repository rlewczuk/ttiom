# ttiom: agent instructions

ttiom is a C++20 inference engine for DeepSeek-V4.1-Flash on one Tenstorrent Blackhole card and a Zen 5 CPU. It is in early development: today a TTNN stub (`ttiom::add`). `README.md` is for humans; this file is for agents.

## Never

- Never run `claude` or any other agent CLI from the shell. Use your harness's sub-agents.
- Never open the device without the device lock and a timeout (below), and never leave it hung.

## Layout

- `include/ttiom/`, `src/`: the library. `app/`: the executable. `test/`: doctest tests, run by ctest.
- `scripts/`: `quickcheck`, `fullcheck`. `docs/`: the docs listed at the end.
- Work is tracked as CSW Issues in `.cswd/` (git-ignored); the workflows are in `.csw/docs/WORKFLOWS.md`.

## Environment

- Machine values are in `.cswd/machine.env` (git-ignored, also reachable from every Worktree through its `.cswd` link). The scripts read it. Load it into your own shell with `set -a; . .cswd/machine.env; set +a`. Variables already set in the environment win.
- Machine facts (locks, reset, hardware, tool locations) are in `.cswd/machine.md`.
- tt-metal (TT-Metalium, TTNN) is installed system-wide from `.deb` packages; CMake finds it without a prefix path. Its source checkout is `$TT_METAL_HOME`.

## Build and test

- **Quickcheck** (one command, under 5 minutes; Verification and Recheck run it): `scripts/quickcheck`.
  - It configures `build/` on first use (Ninja, RelWithDebInfo, ccache), builds, and runs every ctest test except label `model` under the device lock.
  - It prints one summary line; the full log is `build/quickcheck.log`. Exit codes are listed in the script header.
- **Focused tests** while developing (one per TDD cycle, never the whole Quickcheck):
  - `scripts/quickcheck -R '<ctest regex>'`;
  - or one doctest case: `cmake --build build && flock -w 600 "$TTIOM_LOCK_DIR/device.lock" timeout 300 build/test/ttiom_tests --test-case='<name>'`.

  Tests that never open the device need no lock.
- **Slow manual checks** (full suite, sanitizers, valgrind, watcher, static analysis): `scripts/fullcheck`; see `docs/TESTING_MANUAL.md`.
- **The device can hang.** Always use a timeout. After a hang, run `$TTIOM_DEVICE_RESET` while holding the device lock; `scripts/quickcheck` does this itself.
- **Log location.** Set `TT_METAL_LOGS_PATH` (the scripts set it to the build directory); otherwise tt-metal writes `generated/` into the current directory.

## Conventions

- C++20 and CMake; follow the style of the surrounding code.
- Test through public interfaces at agreed seams, with expected values from an independent source (skill `tdd`).
- Keep host logic separable from device calls, so that most behaviour is testable on the host.

## Documentation

- Keep docs essential: the main components, key decisions and conventions, the things an agent cannot quickly get from the code.
- Never add changelog-style text, per-symbol documentation, or sections that only describe what a change did. Update the docs a change makes wrong.
- Comment only what the code cannot say (why, invariants, units); most code should explain itself.
- Terms are in `GLOSSARY.md` and decisions in `docs/adr/`, once Issue `002-ENGINE/DOCS` creates them.

## Docs

- `docs/DEBUGGING.md`: debugging, tracing and profiling tools for host and device, how to read their output, and the index of Tenstorrent skills.
- `docs/TESTING_MANUAL.md`: the manual slow checks behind `scripts/fullcheck`.
- `docs/REVIEW.md`: the project's review checklist.
