---
description: Fork scope and handoff for Nano token embedding and Pixtral block MXFP8.
---

# Nano MXFP8 embedding and vision: contract and handoff

## Context

User fork: furedericca-lab/basalt; reference revision: b83c230ecebb8073100662a6c36022b947f0778a. Baseline Nano already packs experts as MXFP4 and many language matrices as MXFP8, but stores its vocabulary embedding and Pixtral block matrices in BF16. There was no prior scope for this change.

## Findings

The existing type-46 codec stores 132 bytes per 128 weights. Embedding/MTP lookups only need selected rows. Initial commit 61c78f97f used staged BF16 projection GEMMs for new packs. The follow-up candidate reuses the Muse encoder's Blackwell block-scaled product, quantizes only one chunk of activations, and keeps the other image stages at their former precision.

## Outcome

**Model-free gate passed; this scope stays open for the Blackwell handoff.** The normal Nano converter writes the new layout, the verifier accepts both new and old packs, and the existing text-only conversion still works. The follow-up also fixes the optional Torch oracle. Real checkpoint conversion, Blackwell execution, serving, MTP drafting and OCR remain unverified.

The [operating procedure](../../docs/precision/mistral5-nano-handoff.md) contains the checkpoint pin and copyable conversion, verify, build, server, text, OCR and MTP checks. The [Wiki entry](../../.wiki/how-to/nano-mxfp8-pack-verification.md) explains how to decide what each check establishes.

## Goals / Non-goals

- Make the two selected changes the standard behavior for new Mistral 5 Nano conversions; retain native vision, MTP and loading of legacy BF16 packs.
- No optional precision modes, model downloads, other architectures, expert pruning, deployment or upstream promotion.

## Target files / modules

- Converter and verifier: `tools/convert/checkpoint_mistral5.py`, `tools/convert/verify_mistral5.py`; tests in `tools/convert/test_checkpoint_mistral5.py`.
- Nano runtime: `src/models/mistral5` embedding, prompt, batch, MTP and vision code; existing native product in `src/prefill/moe_mxfp8.cu`. GPU comparison in `src/models/mistral5/kernels/kernels_parity.cpp` and `src/models/mistral5/kernels/vision_mxfp8_parity.hpp`.
- Optional reference: `tools/mistral5_reference.py` reads the exact pack encoding or the original checkpoint embedding. CPU tests in `tools/test_mistral5_reference.py`.
- Format, numerical contract and handoff live under `docs/model-file`, `docs/models`, and `docs/precision`.

## Constraints

Use the existing pack format, type-46 codec, native MXFP8 product and normal CLI. Preserve BF16 for the original packs and unchanged image stages. Stage explicitly bounded buffers. No new flags for precision. Fail clearly on inconsistent layout. Do not use the original model's quality figures for this fine-tune.

## Boundaries

Only the token embedding and the four large projection groups (QKV, attention output, MLP gate/up, MLP down) of each Pixtral block may change. All other payloads including experts, router, MTP weights, patch convolution, norms, merger, adapters and tokenizer must be untouched.

## Decision Summary

| Decision | Evidence Source | Evidence Strength | Conflict | Result | Confidence Reason |
|---|---|---|---|---|---|
| Default new Nano conversion; preserve old reads | User request; two CLI-generated fixtures | Direct for pack conversion/verification | Resolved: existing published pack uses BF16 | Select based on actual stored layout at load/verify time | Unmodified revision and candidate both produced verifiable fixtures |
| Use native W8A8 for packed image projections | Muse encoder and established block-scaled product; CUDA compilation | Build/source, not runtime | None | No BF16 matrix staging on the packed path; reuse scratch for one chunk of activations | Disk arithmetic is unchanged; latency/quality/resource claims still need hardware |
| Keep a true checkpoint embedding reference | CPU Torch oracle regression | Tested with actual synthetic checkpoint and pack | Fixed: the old reader assumed BF16 | `--pack` reads encoded rows; `--checkpoint` reads source BF16 | Cases cover both layouts, rejection, prompt and draft |

## Verification surface

Without model downloads, run from the checkout with the repository's converter dependencies:

```bash
python -m unittest discover -s tools/convert -p test_checkpoint_mistral5.py -v
python -m unittest discover -s tools/convert -p test_convert.py -v
python -m unittest discover -s tools -p test_mistral5_reference.py -v
g++ -std=c++17 -Wall -Wextra -fsyntax-only -Iinclude -Isrc src/models/mistral5/pack.cpp
```

Use the operating procedure for phase 1: verify a fresh real pack, build with CUDA, run CTest, validate both HTTP responses and a nonzero offered-draft counter on a fresh server. Keep logs private and record only non-sensitive results. For phase 2, compare baseline/candidate on the same pinned weights before claiming quality, speed or RAM/VRAM improvements.

## Escalation triggers

Stop release qualification if target/untouched bytes differ outside the allowlist, a legacy pack fails, the build fails, either smoke answer is wrong or the offered-draft counter remains zero. Do not treat weight availability, successful conversion or an HTTP 200 as proof of inference quality.

## Rollback

Keep the old pack and create new outputs alongside it. Run the original pack with its original engine, or run the original converter revision in a separate checkout to regenerate it. Do not feed a new pack to an older binary.

## Open questions

On the pinned Blackfrost weights: real pack size, resident/peak RAM and VRAM, CUDA parity, quality and throughput. These are handoff checks, not claims of this model-free acceptance.

## Execution log / evidence updates

- 2026-12-20: 17 Nano tests and 48 converter regression tests passed; pack translation unit passes standalone C++17 syntax checking. An independent CPU reader check matched 512/512 known E4M3 outputs across 16 scale groups. The regression suite also checks a hand-encoded two-row matrix.
- Compared the actual old and new CLI on a deterministic, vision+MTP fixture: 9/110 tensor payloads changed; all other 101 and all tokenizer/expert sections matched. Invalid dimensions, nonfinite source, mixed formats, damaged bytes and valid checksums with invalid offsets were rejected. Both old and new packs verified against the synthetic source.
- The two target groups saved 473,928 bytes in the fixture; it remained in the same 2 MiB section-alignment bucket and its whole pack grew 52 bytes. Full-geometry payload arithmetic gives 2.202 GiB, not measured at runtime. No GPU or real checkpoint was available for this gate.
- Follow-up from 61c78f97f: corrected optional text and MTP reference rows, with three passing CPU PyTorch regressions; the prior 65 converter tests also pass. Standalone CUDA 13.5.79 builds for sm_120a compiled the changed vision and embedding-kernel units and the shared native product. The encoder, embedding callers and parity test compiled as C++ objects. The new activation, projection, tail and residual checks still require a Blackwell device. Use the same pack with the baseline and the candidate to isolate the change to vision compute.
- Review follow-up: added a dense comparison of native MXFP8, previous-precision cuBLAS BF16 and FP64 on the same exact operands, plus an unthresholded activation-rounding diagnostic. The test compiled (C++20) and linked to official CUDA/cuBLAS; no GPU was available, so no error numbers are claimed. The generated picture's actual CPU plan is 27 × 21 cells, 2,268 raw patches, 220 after the 2,048-row boundary. The ink starts at patch 2,056 (zero-based). Encoder and API results remain GPU gates.
- Upstream sync at fd622e596: kept the moved `residual_parity.hpp` suite and the fork's separate embedding and native vision tests. Audited the shared MXFP8 staging and MTP/window changes against the fork call sites; no fork feature was behaviorally replaced by upstream in this sync.
- On the joined tree, 68 CPU tests passed. The upstream and fork converters independently built packs from the same synthetic checkpoint; both verified. Only 9 intended tensors changed, with the other 101 tensors and all 6 non-meta/non-gguf sections byte-identical. CUDA 13.5.79 compiled 7 targeted sm_120a translation units and C++20 compiled 14 model/test translation units. Full engine/GPU execution, Blackfrost quality and ABBA are still pending on target hardware.
