# ttiom

Minimal TTNN stub project: elementwise tensor addition on a Tenstorrent device.

- `libttiom` — library with `ttiom::Device` (opens/closes a mesh device) and
  `ttiom::add(device, a, b, rows, cols)` (elementwise `a + b` via `ttnn::add`, BFLOAT16).
- `ttiom` — executable that adds two 32x64 tensors and checks the result.
- `test/` — doctest unit tests for `libttiom`.

## Build

Requires the `tt-nn` / `tt-metalium` CMake packages and `doctest-dev`.
With a system-wide SDK install:

```sh
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build -j
```

With a tt-metal build tree instead, point CMake at its `lib/cmake` directory
(not the build root, whose top-level config is incomplete):

```sh
cmake -S . -B build -DBUILD_TESTING=ON \
  -DCMAKE_PREFIX_PATH=$TT_METAL_HOME/build_RelWithDebInfo/lib/cmake
```

## Run

The device can hang, so always use a timeout:

```sh
timeout 300 ./build/ttiom
timeout 300 ctest --test-dir build --output-on-failure
```

If a run hangs, reset the device with `/home/rlew/bin/ttnn_reset`.
