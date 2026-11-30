# Developing ttiom

Building for development, the path options, and the rules for sharing the machine. Tests: `docs/TESTING_MANUAL.md`. Debugging: `docs/DEBUGGING.md`. Agents' rules: `AGENTS.md`.

## Building

With the presets of `CMakePresets.json` (Ninja, RelWithDebInfo, tests on, in `build/`):

```sh
cmake --preset default
cmake --build --preset default
```

With plain commands:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=ON
cmake --build build
```

This builds the library `libttiom`, the programs `build/ttiom` and `build/ttiom-server`, and the tests in `build/test/`.

ttiom builds against the installed tt-metal packages (README § Installing tt-metal), never against a source tree. Keep a tt-metal checkout as the reference for how it behaves, and for `tools/tt-triage.py` and `python_env`:

```sh
export TT_METAL_HOME=/usr/libexec/tt-metalium    # only the profiler's default output directory, which is not writable there: docs/DEBUGGING.md
export TT_METAL_SRC=<tt-metal checkout>
```

`scripts/check-style` checks the C++ files with clang-format (tt-metal's `.clang-format`) and `python/` with ruff; `scripts/check-style --fix` rewrites them.

## Path options

Machine paths are CMake cache options and environment variables of the same names (the user-facing ones: README § Path options). Nothing machine-specific is committed.

| Name | Holds | CMake type |
|---|---|---|
| `TTIOM_MODEL_DIR` | the Model Directory | PATH |
| `TTIOM_DATA_DIR` | large fixtures and outputs; their owners make the subdirectories (`ref/`, `refdata/` (the golden data, write-once), `teacher/`, `traces/`) | PATH |
| `TTIOM_LOCK_DIR` | `device.lock` and `ram.lock` (§ Shared machine) | PATH |
| `TTIOM_DEVICE_RESET` | the device reset command | FILEPATH |
| `TTIOM_CHECKPOINT_DIR` | the original checkpoint | PATH |
| `TTIOM_ISTA_DIR` | the ISTA GSQ-RCO GGUF | PATH |
| `TTIOM_OPENRESPONSES_DIR` | the Open Responses checkout, for the opt-in OR compliance test (`server_or_compliance`) | PATH |
| `TTIOM_BUN` | bun, for the opt-in OR compliance test | FILEPATH |
| `TTIOM_TMP_DIR` | temp files of the tests and tools (`docs/TESTING_MANUAL.md` § Test temp files); the scripts make `$TTIOM_TMP_DIR/<checkout dir name>` the `TMPDIR` | environment only |
| `TTIOM_TEST_TMP_DIR` | tmpfs temp files of the ctest `pytest_host*` entries only | environment only |

The machine's values live in `.cswd/machine.env` (git-ignored), as `NAME=value` lines; `TTIOM_ENV=<file>` names another file. `scripts/quickcheck`, `scripts/fullcheck` and `scripts/device-run` load it, and variables already in the environment win. For your own shell: `set -a; . .cswd/machine.env; set +a`.

A git-ignored `CMakeUserPresets.json` can set the cache options, e.g. for an IDE; configure it with `cmake --preset local`:

```json
{
  "version": 3,
  "configurePresets": [
    {
      "name": "local",
      "inherits": "default",
      "cacheVariables": {
        "TTIOM_MODEL_DIR": "<model-dir>",
        "TTIOM_LOCK_DIR": "<lock-dir>",
        "TTIOM_DEVICE_RESET": "<reset-command>"
      }
    }
  ]
}
```

Which value wins:

- The cache options default to empty and are never filled from the environment; only a preset or `-D` sets them.
- A non-empty cache value reaches every ctest test and wins over ctest's environment. An empty one adds nothing, so the test sees the environment.
- The Python tools (`ttiom.paths`) read only the environment. No value is compiled into a binary.
- `TTIOM_TMP_DIR`, when non-empty, wins over an inherited `TMPDIR`; set it empty to keep `TMPDIR` as it is.

A test that needs an unset option is skipped with a message naming it, never failed: `NEEDS` in `ttiom_add_test()`, the marker `needs` in pytest. Code that requires a value (`ttiom.paths.require()`, `ttiom::test::require_path()`) fails with `<NAME> is not set; see README "Path options"`.

## Shared machine

The device and most of the RAM are shared by everyone on the machine: people, agents and the test scripts. `scripts/device-run` runs a job under their locks with a time limit, and resets the device after a failed device job. Anything that opens the device runs through it:

```sh
scripts/device-run --device --timeout 300 -- build/test/test_add
```

Usage: `scripts/device-run [--device] [--ram] [--timeout S] [--wait S] -- CMD [ARGS...]` (`--help` for the details).

- **Locks:** `--device` takes `$TTIOM_LOCK_DIR/device.lock`; `--ram`, for jobs using more than ~16 GB of RAM, takes `$TTIOM_LOCK_DIR/ram.lock`. Both are exclusive `flock` locks, taken in that order, each waited for at most `--wait` seconds (default `TTIOM_DEVICE_WAIT`, else 600). The job sees the held locks in `TTIOM_LOCKS_HELD` (e.g. `device,ram`), and a device-run inside it does not take them again.
- **Timeout:** after `--timeout` seconds (default 3600) the job's process group gets SIGTERM, then SIGKILL after `$TTIOM_KILL_GRACE` seconds (default 30). SIGTERM, SIGINT or SIGHUP to device-run stops the job the same way.
- **Reset:** after a `--device` job ends with any non-zero status, device-run runs `$TTIOM_DEVICE_RESET` (limit 300 s) while still holding `device.lock`; it cannot tell a hang from other failures. Only the device-run that took the lock resets. A reset by hand: `scripts/device-run --device --timeout 300 -- "$TTIOM_DEVICE_RESET"`.
- **Output:** stdout is the job's alone. device-run's own messages go to stderr, prefixed `device-run:`.

| Exit | Meaning |
|---|---|
| the job's status | the job ended by itself |
| 124 | the timeout stopped the job |
| 137 | the job ignored SIGTERM and was killed |
| 128+N | device-run got signal N |
| 64 | usage error, `TTIOM_LOCK_DIR` (for a lock) or `TTIOM_DEVICE_RESET` (for `--device`) is unset, or `TTIOM_TMP_DIR` cannot be created |
| 70 | the device reset failed: the device may be unusable |
| 75 | a lock stayed busy for `--wait` seconds; the job did not run |
| 127 | the command cannot be run; no lock was taken and no reset run |

## tt-metal changes

Every tt-metal change (a fix, a missing op or header, an upstream update) is an Issue of its own. Agents work in worktrees `$TT_METAL_SRC/../tt-metal.worktrees/<name>`, never switch the checkout of `$TT_METAL_SRC`, and never build or install the packages or push.

- `ttiom/main`, the integration branch: upstream plus every fix, each merged in. The packages are built from it.
- `ttiom/<slug>`, one per fix: only that fix, so it can be submitted upstream on its own. Cut it from `git -C $TT_METAL_SRC merge-base ttiom/main origin/main`, never from `ttiom/main`; a fix that needs another is cut from that fix's branch, and its Issue says so. Keep it until upstream has merged the fix; never squash, rebase or cherry-pick it into `ttiom/main`.
- `candidate/<slug>`, short-lived: `ttiom/main` plus one change merged with `--no-ff` (an upstream update: `origin/main` merged in, as `candidate/update-<date>`). Conflicts are resolved here. The user builds and installs the packages from it, and `scripts/fullcheck full` runs. On a pass, fast-forward `ttiom/main` to it (`merge --ff-only`); on a failure `ttiom/main` stays and the packages are reinstalled from it. Delete the candidate either way.

Upstream submission is the user's, one fix at a time: the fix branch is rebased onto upstream of that time.
