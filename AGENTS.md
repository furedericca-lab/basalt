# AGENTS.md

Basalt is a local inference engine built for NVIDIA Blackwell (sm_120, and sm_121 on the integrated Blackwell of an Arm64
machine) on Linux and Windows. A model runs on one Blackwell GPU, optionally with more GPUs as peer expert tiers, and, for the mixture-of-experts models, system RAM holding the rest (a dense model runs fully on one GPU). The C++/CUDA engine is in `src/` and `include/`, each model's own code under `src/models/<model>`, and the Python server with an OpenAI- and Anthropic-compatible API is in `serve/`.

## Rules

[CONTRIBUTING.md](CONTRIBUTING.md) is the project's rulebook and applies to agents in full: scope, platform and model layering, one fast path, what every change must include, benchmark hygiene, commits and docs. The rules below are only for agents.

- **Design the end state first.** Before writing code, design the architecture properly and read similar code. If a model already implements the feature, reuse that logic or make it shared. Do not propose features or improvements before testing them and checking the architecture.
- **Flag odd numbers.** Sanity-check every result before reporting it (size against speed, run-to-run spread, earlier numbers) and report anything odd with its suspected cause.
- **Read before answering.** Check the code, docs and existing results before stating a fact about Basalt.
- **Prevent duplicate PRs and require evidence.** Before proposing or opening a PR, check open issues and PRs for the same work. Don’t claim ABBA or KLD validation is complete unless the underlying run evidence is available, verifiable, and tied to the candidate and baseline revisions.
- **No amends, no force-pushes.** Always make new commits.
- **PR merges.** Use rebase and merge so commit messages keep their titles (prefer rebase and merge for larger commits; squash is fine for smaller commits).
- **Don't push or publish anywhere** (GitHub, HF, any remote) without the user's approval.
- **Don't write tools nobody asked for.**

## Fork upkeep: Nano MXFP8

- Keep fork `main` an exact fast-forward mirror of fetched upstream `main`; keep fork work on `nano-mxfp8-embed-vision`.
  Merge fresh upstream into the published branch. Never amend shared commits, rebase a published branch, or force-push.
- On every sync, audit each fork delta from the merge base against upstream behavior and format/API compatibility.
  Keep unimplemented pieces, reduce partially upstreamed pieces to the residual, and retire only tested, equivalent
  behavior in a new commit. Prefer the upstream shared implementation and do not duplicate its refactors or tests.
- Preserve the Nano pack's two targets: token embedding and the four large Pixtral projections only.
  Check converter and verifier allowlists, row/scale layouts, and byte identity for routed experts, MTP weights, router,
  tokenizer and other untargeted tensors. Retain old BF16 pack loading, `--no-vision` and the existing serving API.
- Recheck embedding lookups through direct/graph/batch prompt and single/batch MTP after scheduling or scratch changes.
  For vision, keep the native Blackwell MXFP8 projection path, the legacy BF16 path and the dense/cross-chunk coverage.
  Preserve both suites when upstream moves parity helpers. Check shared MXFP8 changes to tiling, scales and stream order.
- Rerun the converter/verifier and Torch regressions plus CUDA compilation for touched code. Record evidence and gaps
  in the [Nano scope](.scopes/nano-mxfp8-embed-vision/nano-mxfp8-embed-vision-contract.md); use its linked handoff for
  hardware parity, text/MTP, OCR and ABBA checks. CPU and compile results do not establish hardware quality or speed.
