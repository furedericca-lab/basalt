---
title: Verify Nano MXFP8 packs and MTP/vision after conversion
type: how-to
status: current
scope: nano-mxfp8-embed-vision
related_scopes: []
related_files:
  - path: tools/convert/checkpoint_mistral5.py
    role: owner
  - path: tools/convert/verify_mistral5.py
    role: owner
  - path: tools/convert/test_checkpoint_mistral5.py
    role: test
  - path: docs/precision/mistral5-nano-handoff.md
    role: doc
code_anchors:
  - id: nano-layout-verification
    kind: function
    file: tools/convert/verify_mistral5.py
    symbol: verify
    role: defines
source_docs:
  - docs/precision/mistral5-nano-handoff.md
tags: [mistral5, mxfp8, pixtral, mtp, verification]
last_checked: 2026-12-20
updated: 2026-12-20T10:16:00Z
---

# Verify Nano MXFP8 packs and MTP/vision after conversion

## Nano layout verification

**Start with the regular converter.** A vision-enabled Nano pack keeps the vocabulary embedding and Pixtral block projections in MXFP8; the existing text-only mode omits vision. The verifier compares payloads with the original checkpoint, so keep that exact revision available. Run the current fork's binary when testing a new pack; an older converter/engine pair is for the BF16 baseline.

Use the [step-by-step runbook](../../docs/precision/mistral5-nano-handoff.md) for copyable commands. Its gates answer different questions:

1. **Without weights:** use the synthetic test first to rule out conversion/layout regressions. It checks MXFP8 values, component boundaries and the old pack layout; it cannot exercise CUDA or predict OCR accuracy.
2. **On the target machine:** convert into a new file, then independently verify against the same checkpoint. Build the kernels and start a fresh local server. Ask a known text question and send an actual number-card image without the digits in the prompt. Require correct digits in both replies and a positive offered-draft counter; a config value or a zero counter cannot establish that MTP actually ran.
3. **For quality or resource claims:** compare both packs from the same fine-tune and control context, KV, placement, power and warmup. Record file bytes, host RSS and per-card peak VRAM separately. Aligned on-disk size, mapped host memory and scratch allocation are different measurements.

For current results, unresolved hardware validation and rollback, see the [scope contract](../../.scopes/nano-mxfp8-embed-vision/nano-mxfp8-embed-vision-contract.md).
