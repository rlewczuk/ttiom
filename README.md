# ttiom

ttiom is an inference engine for DeepSeek-V4.1-Flash-1017 on a PC with one 32 GB Tenstorrent Blackhole card (p150a) and a Zen 5 CPU, for one user at a time. The model's Routed Experts don't fit on the card: an Expert Cache in device memory holds the Hot Experts, and the CPU computes the rest from low-bit copies held in RAM.

Status: early development. The engine is still a TTNN stub (`ttiom::add`, an elementwise add on the device); what exists is the build, the tests and the tooling for the shared machine. Terms are defined in `GLOSSARY.md` and decisions in `docs/adr/`.

## Requirements

- Linux with one Tenstorrent Blackhole card and its driver.
- CMake ≥ 3.22, Ninja and a C++20 compiler.
- `doctest-dev` (Ubuntu: `sudo apt install doctest-dev`).
- [uv](https://docs.astral.sh/uv/), for `python/`, the Python tests and the style tools.
- The tt-metal packages (§ Installing tt-metal).

## Installing tt-metal

ttiom builds against the installed tt-metal `.deb` packages (TT-Metalium and TTNN), never against a source tree. CMake finds them with no prefix path. They are Debug builds of the branch `ttiom/main` of a tt-metal source checkout, created at upstream `7c718fa4f43`.

In the tt-metal checkout:

```sh
git checkout ttiom/main
./build_metal.sh --debug --build-packages
sudo apt install ./build_Debug/*.deb
```

Then set, e.g. in the shell profile:

```sh
export TT_METAL_HOME=/usr/libexec/tt-metalium
export TT_METAL_SRC=<tt-metal checkout>
```

- The runtime finds its root from the package itself; `TT_METAL_RUNTIME_ROOT` overrides it. `TT_METAL_HOME` only sets the profiler's default output directory, which is not writable there, so profiling sets `TT_METAL_PROFILER_DIR` (`docs/DEBUGGING.md`).
- `TT_METAL_SRC` is the reference for how tt-metal behaves, and holds the package builds, `tools/tt-triage.py` and `python_env`.
- An op or header that is in the source but missing from the packages is added to them by a tt-metal change (§ tt-metal changes).

## Building ttiom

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

This builds the library `libttiom`, the executable `build/ttiom` (it adds two tensors on the device and checks the result) and the tests in `build/test/`. Anything that opens the device runs through `scripts/device-run` (§ Shared machine).

## Path options

Machine-specific paths are CMake cache options and environment variables of the same names. Nothing machine-specific is committed.

| Name | Holds | CMake type |
|---|---|---|
| `TTIOM_MODEL_DIR` | the Model Directory | PATH |
| `TTIOM_DATA_DIR` | large fixtures and outputs; their owners make the subdirectories (`ref/`, `refdata/` (the golden data, write-once), `teacher/`, `traces/`) | PATH |
| `TTIOM_LOCK_DIR` | `device.lock` and `ram.lock` (§ Shared machine) | PATH |
| `TTIOM_DEVICE_RESET` | the device reset command | FILEPATH |
| `TTIOM_CHECKPOINT_DIR` | the original checkpoint; development only | PATH |
| `TTIOM_ISTA_DIR` | the ISTA GSQ-RCO GGUF; development only | PATH |

The machine's values live in `.cswd/machine.env` (git-ignored), as `NAME=value` lines; `TTIOM_ENV=<file>` names another file. `scripts/quickcheck`, `scripts/fullcheck` and `scripts/device-run` load it, and variables already in the environment win. For your own shell, load the file or export the values:

```sh
set -a; . .cswd/machine.env; set +a
export TTIOM_MODEL_DIR=<model-dir> TTIOM_LOCK_DIR=<lock-dir> TTIOM_DEVICE_RESET=<reset-command>
```

A git-ignored `CMakeUserPresets.json` can set the cache options too, e.g. for an IDE; configure it with `cmake --preset local`:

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

A test that needs an unset option is skipped with a message naming it, never failed: `NEEDS` in `ttiom_add_test()`, the marker `needs` in pytest. Code that requires a value (`ttiom.paths.require()`, `ttiom::test::require_path()`) fails with `<NAME> is not set; see README "Path options"`.

## Shared machine

The device and most of the RAM are shared by everyone on the machine: people, agents and the test scripts. `scripts/device-run` runs a job under their locks with a time limit, and resets the device after a failed device job. Anything that opens the device runs through it:

```sh
scripts/device-run --device --timeout 300 -- build/ttiom
```

Usage: `scripts/device-run [--device] [--ram] [--timeout S] [--wait S] -- CMD [ARGS...]` (`--help` for the details).

- **Locks:** `--device` takes `$TTIOM_LOCK_DIR/device.lock`; `--ram`, for jobs using more than ~16 GB of RAM, takes `$TTIOM_LOCK_DIR/ram.lock`. Both are exclusive `flock` locks, taken in that order, each waited for at most `--wait` seconds (default 600). The job sees the held locks in `TTIOM_LOCKS_HELD` (e.g. `device,ram`), and a device-run inside it does not take them again. The locks are free once device-run exits.
- **Timeout:** after `--timeout` seconds (default 3600) the job's process group gets SIGTERM, then SIGKILL after `$TTIOM_KILL_GRACE` seconds (default 30). SIGTERM, SIGINT or SIGHUP to device-run stops the job the same way.
- **Reset:** after a `--device` job ends with any non-zero status, device-run runs `$TTIOM_DEVICE_RESET` (limit 300 s; a reset takes ~41 s) while still holding `device.lock`. It cannot tell a hang from other failures, so every failure gets a reset; it never resets otherwise. Only the device-run that took the lock resets. A reset by hand, after a hung job outside device-run has been killed: `scripts/device-run --device --timeout 300 -- "$TTIOM_DEVICE_RESET"`.
- **Output:** stdout is the job's alone. device-run's own messages go to stderr, prefixed `device-run:`.

| Exit | Meaning |
|---|---|
| the job's status | the job ended by itself |
| 124 | the timeout stopped the job |
| 137 | the job ignored SIGTERM and was killed |
| 128+N | device-run got signal N |
| 64 | usage error, or `TTIOM_LOCK_DIR` (for a lock) or `TTIOM_DEVICE_RESET` (for `--device`) is unset |
| 70 | the device reset failed: the device may be unusable |
| 75 | a lock stayed busy for `--wait` seconds; the job did not run |
| 127 | the command cannot be run; no lock was taken and no reset run |

## Tests

Every test has exactly one ctest label:
- `host`: no device, under ~16 GB of RAM, no Model Directory and no weight payloads;
- `device`: opens the device; fixture-sized;
- `model`: the full model, from the Model Directory or the source weights.

Tests are registered with `ttiom_add_test()` (`cmake/TtiomTest.cmake`), which sets the label, the timeout and the skip rules. Each area has one doctest executable `test_<area>`, built from `test/test_<area>.cpp` and registered as `<label>_<area>`.

- `scripts/quickcheck`: the style check, the build, then the `host` and `device` tests, in under 5 minutes. It prints one summary line; the log is `build/quickcheck.log`.
- `scripts/fullcheck`: the slow checks run by hand (static analysis, sanitizers, valgrind, the tt-metal watcher, a clang build, and every test including `model`); see `docs/TESTING_MANUAL.md`.

Plain ctest, after building:

```sh
ctest --test-dir build -L host
scripts/device-run --device -- ctest --test-dir build -L device
scripts/device-run --device --ram --timeout 7200 -- ctest --test-dir build
```

The test presets `host`, `device` and `model` select the same labels, e.g. `ctest --preset host`.

The Python tests live in `python/tests/`; ctest runs them as `pytest_host`, `pytest_device` and `pytest_model`. Directly:

```sh
uv run --project python pytest
```

Their markers (`python/tests/conftest.py`; `--strict-markers` is on):
- `device`, `ram`: skipped unless that lock is in `TTIOM_LOCKS_HELD`, so run under `scripts/device-run --device` or `--ram`;
- `model`: for selection only (`-m model`);
- `needs("TTIOM_<X>", ...)`: skipped while one of these path options is unset.

`scripts/check-style` checks the C++ files with clang-format (tt-metal's `.clang-format`) and `python/` with ruff; `scripts/check-style --fix` rewrites them. quickcheck runs it first.

## tt-metal changes

Every tt-metal change is an Issue of its own: an upstream update, a fix, or adding a missing op or header to the packages.

1. The agent makes the change on a branch `ttiom/<slug>` of the source checkout. For an update, that branch is cut from `ttiom/main` and upstream is merged into it.
2. The agent asks the user to build and install the packages from that branch (§ Installing tt-metal), then runs the full test set: `scripts/fullcheck full`. Agents never build or install the packages themselves.
3. On a pass, the branch is merged into `ttiom/main` and the record line below is updated. On a failure, the user reinstalls the packages from `ttiom/main`.

## Last passing tt-metal commit

The commit of the installed `tt-metalium` package that the tests last passed against: the short sha in `dpkg-query -W -f='${Version}' tt-metalium`, expanded with `git -C $TT_METAL_SRC rev-parse`.

Last passing ttiom/main commit: 962a1f71e69d4c9a67947f5932b4158a9bc6c134 (2026-11-01, labels: host, device, 3 tests)

## License

Apache License 2.0: `LICENSE` and `NOTICE`. Copied and linked third-party code, with its licenses: `THIRD_PARTY_NOTICES.md`.
