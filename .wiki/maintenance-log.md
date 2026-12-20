---
title: Maintenance Log
type: maintenance-log
status: current
updated: 2026-12-20T10:15:37Z
---

# Maintenance Log

Append-only history for wiki updates caused by scope work, implementation closeout, or knowledge refresh.

## 2026-12-20T10:16:48Z [nano-mxfp8-embed-vision]

- Summary: Added the first Nano pack, MTP and vision verification checklist; linked the fork runbook and scope.
- Pages: .wiki/how-to/nano-mxfp8-pack-verification.md
- Verification: python -m unittest discover -s tools/convert -p test_checkpoint_mistral5.py -v
- Residual risk: Target checkpoint, CUDA build, inference and resource measurements require a Blackwell machine.

## 2026-12-20T10:47:52Z [nano-mxfp8-embed-vision]

- Summary: Record source embedding oracle and same-pack native vision comparison.
- Pages: .wiki/how-to/nano-mxfp8-pack-verification.md
- Verification: python -m unittest discover -s tools -p test_mistral5_reference.py -v
- Residual risk: No GPU execution or real-checkpoint measurement.

## 2026-12-20T10:55:31Z [nano-mxfp8-embed-vision]

- Summary: Added dense native/cuBLAS parity and the cross-chunk vision fixture to the handoff.
- Pages: .wiki/how-to/nano-mxfp8-pack-verification.md
- Verification: python tools/mistral5_vision_gate.py --make --images DIR
- Residual risk: GPU numerical parity and encoder/OCR are pending.
