# On-device dequantization of Hot Experts

## A Routed Expert's Device Variant also exists in Coded Form
_Superseded by: docs/adr/retire-native.md, "Routed Experts' Device Variants exist only in Coded Form"_

_Issue: 004-IQUANTS_

Amends `docs/adr/002-engine.md`, "Two variants per Routed Expert": a Routed Expert's Device Variant also exists in Coded Form, the checkpoint's MXFP4 (E2M1 codes, one E8M0 scale per 32 along K) decoded on the vector unit inside the matmul kernel, beside the Native Form of that decision. `cache.expert_form`, read at startup, picks one form for the whole engine, and `native` stays the default. Evidence: on the same build Coded Form gives ×1.38 the Expert Cache slots (596 → 824), losslessly, with decode ×1.030, prefill ×1.019 and the 32-session aggregate ×1.052 (`004-IQUANTS/FINAL-BENCH` `findings.md`, `docs/PERF.md` § Hot Experts in Coded Form). Rejected: the Host Variant's values as codes (B, not probed once A passed), lossy block-float forms (C1 with an unmeasured KL, the others likely below the quality floor), the GGUF bits decoded with lookups (D), and mixing forms per layer or a two-tier Expert Cache.

## Coded Form Routed Experts are lossless

_Issue: 004-IQUANTS_

Amends `docs/adr/002-engine.md`, "IQ2_XXS Device Variants stay bfp4_b": in Coded Form every Routed Expert is lossless at 18,800,640 B in every layer, less than the 19.9 MB of an all-bfp4_b Hot Expert, so the bfp4_b rule stays for Native Form only. Evidence: `default` KL 0.0788 against Native Form's 0.0851 on the same build (top-1 89.43 against 88.89 %).

## Coded Form Device Variants are frozen in a Coded Pack
_Amended by: docs/adr/retire-native.md, "The Device Pack holds no Routed Experts"_

_Issue: 004-IQUANTS_

Amends `docs/adr/002-engine.md`, "Device Variants are frozen in a Device Pack": Coded Form Device Variants are frozen in a separate Coded Pack, a GGUF v3 file with the Device Pack's checksum and manifest conventions, added to an existing Model Directory; dense weights come from the Device Pack in both modes, and a Promotion stays a plain read. A separate file keeps Coded Form optional, and retiring either form deletes one file's experts.
