---
description: Fork scope and handoff for Nano token embedding and Pixtral block MXFP8.
---

# Nano MXFP8 embedding and vision: contract and handoff

## Context

User fork: furedericca-lab/basalt; reference revision: b83c230ecebb8073100662a6c36022b947f0778a. Baseline Nano already packs experts as MXFP4 and many language matrices as MXFP8, but stores its vocabulary embedding and Pixtral block matrices in BF16. There was no prior scope for this change.

## Findings

The existing type-46 codec stores 132 bytes per 128 weights. Embedding/MTP lookups only need selected rows. Pixtral's BF16 GEMMs can stage a packed layer and expand one projection (or the active MLP pair) into shared scratch. A whole FP16/BF16 vocabulary or tower copy defeats the memory goal.

## Outcome

**Model-free gate passed; this scope stays open for the Blackwell handoff.** The normal Nano converter writes the new layout, the verifier accepts both new and old packs, and the existing text-only conversion still works. Real checkpoint conversion, CUDA compilation, serving, MTP drafting and OCR have not yet been run.

The [operating procedure](../../docs/precision/mistral5-nano-handoff.md) contains the checkpoint pin and copyable conversion, verify, build, server, text, OCR and MTP checks. The [Wiki entry](../../.wiki/how-to/nano-mxfp8-pack-verification.md) explains how to decide what each check establishes.

## Goals / Non-goals

- Make the two selected changes the standard behavior for new Mistral 5 Nano conversions; retain native vision, MTP and loading of legacy BF16 packs.
- No optional precision modes, model downloads, other architectures, expert pruning, deployment or upstream promotion.

## Target files / modules

- Converter and verifier: `tools/convert/checkpoint_mistral5.py`, `tools/convert/verify_mistral5.py`; tests in `tools/convert/test_checkpoint_mistral5.py`.
- Nano runtime: `src/models/mistral5` embedding, prompt, batch, MTP and vision code; accelerator kernels in `src/kernels/cuda`. GPU comparison in `src/models/mistral5/kernels/kernels_parity.cpp`.
- Format, numerical contract and handoff live under `docs/model-file`, `docs/models`, and `docs/precision`.

## Constraints

Use existing pack format, type-46 codec, BF16 vision math and the normal CLI. Stage explicitly bounded buffers. No new flags for precision. Fail clearly on inconsistent layout. Do not use the original model's quality figures for this fine-tune.

## Boundaries

Only the token embedding and the four large projection groups (QKV, attention output, MLP gate/up, MLP down) of each Pixtral block may change. All other payloads including experts, router, MTP weights, patch convolution, norms, merger, adapters and tokenizer must be untouched.

## Decision Summary

| Decision | Evidence Source | Evidence Strength | Conflict | Result | Confidence Reason |
|---|---|---|---|---|---|
| Default new Nano conversion; preserve old reads | User request; two CLI-generated fixtures | Direct for pack conversion/verification | Resolved: existing published pack uses BF16 | Select based on actual stored layout at load/verify time | Unmodified revision and candidate both produced verifiable fixtures |
| Stream the active projection; avoid a full dequantized copy | Runtime source and buffer geometry | Source only until GPU test | None | Expand into bounded BF16 scratch; decode vocabulary rows on demand | Disk payload math is fixed; peak GPU memory and timings require measurement |

## Verification surface

Without model downloads, run from the checkout with the repository's converter dependencies:

```bash
python -m unittest discover -s tools/convert -p test_checkpoint_mistral5.py -v
python -m unittest discover -s tools/convert -p test_convert.py -v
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
- The two target groups saved 473,928 bytes in the fixture; it remained in the same 2 MiB section-alignment bucket and its whole pack grew 52 bytes. Full-geometry payload arithmetic gives 2.202 GiB, not measured at runtime. No CUDA compiler, GPU, or real checkpoint was available for this gate.
