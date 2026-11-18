# Retire today's Native Form Hot path

## Routed Experts' Device Variants exist only in Coded Form

_Issue: RETIRE-NATIVE_

Supersedes `docs/adr/004-iquants.md`, "A Routed Expert's Device Variant also exists in Coded Form", and `docs/adr/002-engine.md`, "IQ2_XXS Device Variants stay bfp4_b"; amends `docs/adr/002-engine.md`, "Two variants per Routed Expert": a Routed Expert's Device Variant is its checkpoint MXFP4 in Coded Form only, and the `cache.expert_form` key and the Native Form Hot path are removed. On one build Coded Form passed every clause of 004-IQUANTS' pass rule (decode ×1.030, prefill ×1.019, 32-session aggregate ×1.052, slots ×1.38, `default` KL 0.0851 → 0.0788; `004-IQUANTS/FINAL-BENCH` `findings.md`). The user accepted its one worse case, +0.1 s time to first token at 1 session on prompts under about 160 ids. Rejected: keeping both forms behind the key, which keeps a second Hot path, ≈ 405 GB of Device Pack and their tests for no measured use.

## The Device Pack holds no Routed Experts

_Issue: RETIRE-NATIVE_

Amends `docs/adr/002-engine.md`, "Device Variants are frozen in a Device Pack", and `docs/adr/004-iquants.md`, "Coded Form Device Variants are frozen in a Coded Pack": the Model Directory keeps two packs under their names, the Device Pack (every weight but the Routed Experts, in Native Form) and the Coded Pack (the Routed Experts in Coded Form). `ttiom-convert build` writes both, and the Device Pack's format version is bumped, so a Device Pack with expert regions is refused (no backward compatibility in development). Rejected: one merged pack (rewrites both writers and readers for no gain) and renaming the Coded Pack (each name still says what its file holds).
