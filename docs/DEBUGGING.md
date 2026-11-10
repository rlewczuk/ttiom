# Debugging, tracing and profiling

How to find out what went wrong, or what is slow, on the host and on the Tenstorrent device. Every command here was tried on this project. For the method (feedback loop first, then hypotheses), use skill `diagnosing-bugs`.

Setup assumed below:

```sh
set -a; . .cswd/machine.env; set +a            # machine values (AGENTS.md § Environment)
export TT_METAL_LOGS_PATH=$PWD/build/tt-logs    # otherwise tt-metal writes generated/ into the current directory
DEV="scripts/device-run --device --timeout 450 --"   # prefix for anything that opens the device
```

## Which tool

| Symptom | First | Then |
|---|---|---|
| crash, exception, abort | gdb backtrace | ASan |
| memory error or leak | ASan (`scripts/fullcheck asan`) | valgrind, heaptrack |
| data race, flaky threads | TSan (`scripts/fullcheck tsan`) | |
| slow host code | perf + flame graph | heaptrack for allocation churn |
| device hang | tt-triage on the live process | watcher on a relaunch, then reset |
| wrong numbers from a kernel | DPRINT | watcher, kernel asserts |
| slow device code | device profiler | Tracy timeline |
| which kernel is which | Inspector logs | |

## Host

### gdb and lldb

- Backtrace of a crash: `gdb -q -batch -iex 'set debuginfod enabled off' -ex run -ex bt --args build/test/test_add` (prefix `$DEV` for device tests).
- Core dumps are kept by systemd-coredump: `coredumpctl list`, then `coredumpctl debug <pid> --debugger-arguments="-batch -ex bt"`.
- A hung process: `gdb -p <pid> -batch -ex 'thread apply all bt'` (allowed: `ptrace_scope=0`).
- lldb: `lldb-20 -b -o run -o bt -- <program>`.
- Read the stack from the top down to the first frame in `src/`, `include/` or `test/`; frames in `libtt_metal` or `_ttnncpp` are tt-metal's.

### Sanitizers

- `scripts/fullcheck asan` (ASan + UBSan) and `scripts/fullcheck tsan` build into `build-fullcheck/<step>/` and run every test except `model`. By hand: a separate build directory configured with `-DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all' -DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined`, run with `LSAN_OPTIONS=suppressions=scripts/sanitizers/lsan.supp`.
- tt-metal is not instrumented: the sanitizers see our code only. Its leaks (OpenMPI, initialised even on one host) and its internal races are suppressed in `scripts/sanitizers/`; anything else reported is real.
- **ASan:** the error kind, the stack of the bad access, then where the memory was allocated and freed.
- **UBSan:** `runtime error: <what>` at `file:line`. It continues by default; `-fno-sanitize-recover=all` (as in fullcheck) makes it fatal.
- **TSan:** `WARNING: ThreadSanitizer: data race` with the stacks of both accesses; exit code 66.

### valgrind

- `scripts/fullcheck memcheck`, or `$DEV valgrind --tool=memcheck --leak-check=full --errors-for-leak-kinds=definite --track-origins=yes --suppressions=scripts/sanitizers/valgrind.supp --log-file=vg.%p.log <program>`. The device test takes about a minute; tt-metal forks, so there is one log per process.
- Read `ERROR SUMMARY` at the end of each log. "Conditional jump … depends on uninitialised value" is followed by "Uninitialised value was created by" (its origin). The warnings "unhandled ioctl 0x30000001" and "set address range perms: large range" are harmless.
- `--tool=helgrind` and `--tool=drd` find races in host-only programs; for code that uses tt-metal, use TSan.

### perf and flame graphs

- `perf record -g --call-graph dwarf -o perf.data <program>`, then `perf report -i perf.data --stdio --no-children | head -60`: functions ranked by their own samples. Frame-pointer call graphs lose the caller of leaf functions; `dwarf` keeps it.
- Flame graph: `perf script -i perf.data | sed 's/(anonymous namespace)/anon/g' | inferno-collapse-perf | inferno-flamegraph > flame.svg`. The `sed` works around inferno dropping anonymous-namespace frames. A frame's width is its share of samples.

### heaptrack

`heaptrack -o ht <program>`, then `heaptrack_print ht.zst | tail -40` for the summary (peak memory, allocation count, leaks), with sections for the most calls, the peak consumers and temporary allocations. libc's 4 KB stdout buffer shows up as a leak: ignore it.

### strace and ltrace

- `strace -f -c <program>`: system calls by count and time.
- `strace -f -e trace=openat <program>`: what it opens; `/dev/tenstorrent` means it touches the device.
- `ltrace -c <program>`: libc calls only.

### Static analysis and coverage

- `scripts/fullcheck static`: cppcheck and clang-tidy-20 on `src/`, `app/` and `test/`, using `build/compile_commands.json`.
- Coverage: configure a separate build directory with `-DCMAKE_CXX_FLAGS=--coverage`, run the tests, then `gcovr -r . --txt-metric branch <build dir>`. The branch metric shows untaken branches that line coverage hides.
- `include-what-you-use` is installed for header hygiene.

## Device

Rules for every device tool:
- one device job at a time, under the device lock;
- never enable the watcher, DPRINT and the device profiler together: they share on-chip memory and corrupt each other's data silently;
- the first run of each debug mode recompiles kernels (a few seconds; cache in `~/.cache/tt-metal-cache`);
- a hung device: triage first, while the hung job still runs. device-run resets the device after any failed `--device` job, so once the job ends (its timeout, or killing it) the device is reset. A reset by hand: `scripts/device-run --device --timeout 300 -- "$TTIOM_DEVICE_RESET"`.

### Watcher

- `TT_METAL_WATCHER=1 TT_METAL_WATCHER_APPEND=1 $DEV <program>`, or `scripts/fullcheck watcher`.
- Faults (bad NoC transactions, circular-buffer overflows, kernel asserts, stack overflows) are printed in the program's output: search for `Watcher detected`.
- `$TT_METAL_LOGS_PATH/generated/watcher/watcher.log` has one dump per second, one line per core, with each RISC's last waypoint (`W` means waiting). For a hang you can relaunch, the last waypoints show where each core is parked. Without `_APPEND=1` the log restarts each time a device is opened.

### DPRINT

- In a kernel: `#include "api/debug/dprint.h"` and `DPRINT("n={}\n", n);`. Every print ends with `\n`; the old `DPRINT << x << ENDL()` form is gone. `DPRINT_DATA0(...)` and `DPRINT_DATA1(...)` print from one data-movement RISC only.
- Run with `TT_METAL_DPRINT_CORES=0,0` (logical cores, or `all`), optionally `TT_METAL_DPRINT_FILE=<file>`. Lines look like `0:0-0:BR: n=42`: device, core x-y, RISC.
- ttiom's TTNN ops run tt-metal's kernels; DPRINT works in kernels we write or copy.

### Device profiler

- The decode segments, op by op, with traces: `segment_profile` and its summarizer (`docs/PERF.md` § Decode segments).
- `TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR=<dir> $DEV <program>`. Always set `TT_METAL_PROFILER_DIR`, in the environment the program starts with (tt-metal reads it in static initializers): the default is `generated/` under the package root (`TT_METAL_HOME`), which is not writable.
- `scripts/profile-summary <dir>/.logs/profile_log_device.csv`: count, mean and max duration in µs per RISC and zone. `TT_METAL_PROFILER_CPP_POST_PROCESS=1` also prints per-op device durations.
- Zones in our own kernels: `DeviceZoneScopedN("name")` after `#include "tools/profiler/kernel_profiler.hpp"`.
- Compare device durations of warm runs, not wall time; first runs include kernel compilation.

### Tracy

`$TRACY_BIN_DIR/tracy-capture -o run.tracy -f &`, then `TRACY_SYMBOL_OFFLINE_RESOLVE=1 $DEV <program>`. Without that variable the program crashes at exit while a capture is connected. Read it with `$TRACY_BIN_DIR/tracy-csvexport run.tracy` (host zones) or `tracy-csvexport -g -u run.tracy` (device zones, with the device profiler on). There is no Tracy GUI on this machine.

### tt-triage

- Run it while the hung process is still alive, without the device lock (the hung process holds it): `$TT_METAL_PYTHON $TT_METAL_SRC/tools/tt-triage.py --triage-summary-path=triage.txt`. It shows the op that was running, each RISC's call stack, and NoC and ARC health.
- Afterwards the inspected process may hang while closing the device: kill it, and device-run resets the device.
- On an idle device it exits 0 even when its checks cannot run: read the summary file. `--dev=all` checks DRAM, ARC, telemetry and firmware.

### tt-exalens, tt-smi, Inspector

- tt-exalens: `$TT_METAL_SRC/python_env/bin/tt-exalens --commands="device; exit" --test`; `brxy 0,0 0x0 8` reads 8 words at address 0 of core 0,0.
- `COLUMNS=160 $TT_SMI -ls` lists the board; `$TT_SMI -s --snapshot_no_tty` prints telemetry (temperatures, clocks, power) as JSON.
- Inspector is always on: `$TT_METAL_LOGS_PATH/generated/inspector/*.yaml` lists the kernels with their source files and compile times, which maps a kernel seen in triage back to its source.

## Tenstorrent skills

Read one `SKILL.md` by path when the situation calls for it; never install the plugins. Paths are relative to `$TT_SKILLS_DIR`.

| Situation | Skill |
|---|---|
| a hang | `plugins/tt-debug-tools/skills/tt-triage`, then `tt-watcher` and `tt-asserts` in the same directory |
| wrong numbers from a kernel | `plugins/tt-debug-tools/skills/tt-dprint`, `tt-asserts`, `tt-noc-dump` |
| device performance | `plugins/tt-debug-tools/skills/tt-profiler`, `skills/common/tt-perf-claim-review` |
| host runtime state, raw device memory | `plugins/tt-debug-tools/skills/tt-inspector`, `tt-exalens` |
| writing kernels or ops | `skills/ttnn/ttnn-op-kernel-review`, `skills/metal/tt-l1-memory-review` (checklists to follow while writing) |
| dtypes and math fidelity | `skills/models/tt-precision-review` |
| device hygiene, reset signatures | `plugins/tt-model-bringup/skills/tt-device-usage` |

Choosing skills for a review: `docs/REVIEW.md`.

## Not available here

rr, uftrace and bpftrace are not installed, nor are the GUIs (hotspot, kcachegrind, the Tracy profiler). Use `perf report` text, inferno SVGs, `heaptrack_print` and `tracy-csvexport` instead.
