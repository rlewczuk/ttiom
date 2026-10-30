# Review checklist

Project-specific checks for reviewing a change, on top of the generic Review (correctness, Spec fit, simplicity, tests). A lead generator, not a quota: every finding still needs evidence (`file:line`, a quote, a test or a command).

## C++

- **Ownership:** one owner per resource (RAII); borrowers (references, `std::span`, `std::string_view`) never outlive it; no naked `new`/`delete`; copying is disabled where it would be wrong.
- **Errors:** inputs validated at the layer that owns the contract, before any work or partial update; a failure leaves no half-updated state; cleanup failures don't hide the first error; one error style per layer.
- **Integer safety:** sizes, strides and byte counts computed in a wide enough type, checked for overflow before allocating, indexing or narrowing.
- **Undefined behaviour:** uninitialised reads, dangling views, out-of-bounds access, data races.
- **Concurrency:** shared state has one owner or one lock; ordering and visibility are explicit; no hidden synchronisation in destructors or hot accessors.
- **Headers:** include what you use; keep tt-metal headers, which compile slowly, out of widely included headers.

## Inference engine

- **Contracts:** each contract (shape, dtype, layout, alignment, capability) is owned and validated in one place; unsupported input is rejected or routed on purpose, never silently falls back.
- **Lifetimes across host and device:** memory and objects outlive the device or async work that uses them; the completion that makes reuse safe is explicit.
- **Numerics:** the reference is independent of the code under test; tolerances are justified by dtype, accumulation length and quantisation, not one global epsilon; boundary shapes (tile edges, zero or odd sizes) are covered; tests exercise the intended path, not a fallback.
- **Performance:** no accidental transfer, conversion, allocation, compilation or global synchronisation on the per-token path; speed claims are measured on warm runs against a stated baseline.
- **Simplicity:** one source of truth for each piece of state and each decision; no wrapper, registry, cache or extension point without a current second use; invalid state combinations made unrepresentable; a change should reduce concepts, not move them.

## Tenstorrent

- Device memory is allocated up front, never inside a step.
- Host↔device transfers and layout conversions happen only where the design says.
- Data formats and math fidelity follow the precision decisions of the Spec.
- Op and kernel tests cover shapes that are not multiples of 32, and repeated calls (program cache).
- Watcher, DPRINT and the device profiler are never enabled together.

For device code, read `tt-review-core` first, then at most two domain review skills chosen by the changed paths. Paths are relative to `$TT_SKILLS_DIR` (set in `.cswd/machine.env`):

| The change touches | Skill (`<path>/SKILL.md`) |
|---|---|
| any device code (always first) | `skills/common/tt-review-core` |
| reader, compute or writer kernels; program factories | `skills/ttnn/ttnn-op-kernel-review` |
| circular buffers, L1 use, work split | `skills/metal/tt-l1-memory-review` |
| dtypes, math fidelity, cache precision | `skills/models/tt-precision-review` |
| tests of ops or kernels | `skills/common/tt-test-coverage-review` |
| a speed claim | `skills/common/tt-perf-claim-review` |
| trace capture and replay | `skills/models/tt-trace-review` |

Their severities map to ours: MUST-FIX → `high` (`critical` for silent corruption or a hang), SHOULD-FIX → `medium`, CONSIDER → `low`.

## Documentation

A violation is a `medium` finding.

- Docs carry only what an agent or newcomer needs and cannot get quickly from the code: the main components, key decisions, conventions.
- No changelog-style text ("now also…", "added in…"), no per-symbol documentation, no comments that restate the code.
- A change updates the docs it makes wrong; it does not add sections by default.
