# Blackfrost Nano: MXFP8 embedding and vision

New Mistral 5 Nano conversions have **one** default: the token embedding and each Pixtral block's
Q/K/V, attention output, MLP gate/up and down matrices are type 46 (MXFP8: 4 scale bytes + 128 E4M3 values).
The normal converter and server commands are unchanged. `--no-vision` still omits all vision tensors.
The fork reads and verifies both old BF16 packs and new packs; an old engine cannot load the new format.
No change to routed experts (MXFP4), router, MTP weights, vision patch, norms, merger, adapter or tokenizer.

[Scope and acceptance status](../../.scopes/nano-mxfp8-embed-vision/nano-mxfp8-embed-vision-contract.md) · [Wiki verification checklist](../../.wiki/how-to/nano-mxfp8-pack-verification.md)

## What is verified without Blackfrost or a GPU

The actual converter and verifier run on a deterministic two-layer Pixtral fixture with MTP. Compared with
the unmodified converter at `b83c230ecebb8073100662a6c36022b947f0778a`, 9 of 110 tensor payloads changed:
the embedding and four matrices per vision layer. The other 101, all four tokenizer sections, experts and
experts.layout matched byte for byte. Both packs verified from the checkpoint. The tests also exercise a text-only
pack, wrong-width, nonfinite and mixed encodings, changed source, and flipped section bytes.

| Fixture measure (bytes) | Prior | New |
|---|---:|---:|
| Nine targeted tensor payloads | 978,432 | 504,504 |
| Entire dense `gguf` section, with aligned offsets | 2,772,992 | 2,322,432 |
| Entire synthetic file | 18,910,032 | 18,910,084 |

Section alignment (2 MiB) absorbs the fixture's dense saving; the metadata is 52 bytes longer. **Do not extrapolate
a small file's size delta, CPU working set or conversion latency to the full model.** A hand-encoded matrix
fixture covers E4M3 signs, subnormals, four scales per block and multiple rows. CPU reproduction:
`python -m unittest discover -s tools/convert -p test_checkpoint_mistral5.py -v` with repository dependencies.

For geometry 262,144 × 3,072 and 30 vision blocks of width 2,048, FF width 6,144, **payload arithmetic only**:
embedding saves 0.727 GiB, vision saves 1.476 GiB, total 2.202 GiB. The loader keeps the embedding packed in
mapped RAM (or VRAM when pinning fails). Packed layers stream through two GPU buffers. The native path now runs QKV,
attention output, MLP gate/up and down on the same block-scaled product used by the Muse encoder. Activations are quantized
per 32 values and results accumulate in FP32; BF16 score/value attention and the patch, merger and adapter are unchanged.
The quantized activation planes for one chunk replace the old fixed BF16 matrix scratch (up to 12.375 MiB versus 72 MiB
for this geometry, excluding small plan buffers). Actual RSS, peak VRAM, throughput, image latency, MTP acceptance and
quality have not been measured on Blackfrost.

### Optional text oracle

With CPU PyTorch installed, `python -m unittest discover -s tools -p test_mistral5_reference.py -v` covers both
embedding formats on hand-encoded rows and runs a forward/draft on a converter-made synthetic checkpoint. With
`tools/mistral5_reference.py --pack`, the text and MTP oracle reads the selected pack rows. Add `--checkpoint` to read the
original checkpoint's BF16 embedding rows, so the two sides do not share the same embedding quantization error.

## Phase 1: first real smoke test on a Blackwell machine

Use the **existing local** Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked consolidated checkpoint
(revision `1871c11f1f0132a62c12be506f7b08cff56868df`); do not replace it with stock weights. Check the four
`consolidated-*.safetensors`, `params.json` and `tekken.json` have finished downloading. Use a new output path.
From the checkout, in the project's Python environment and CUDA build environment:

```bash
: "${CKPT:?set CKPT to the completed Blackfrost checkpoint directory}"
: "${OUT:?set OUT to a new absolute .basalt path}"
python tools/convert/convert.py --checkpoint "$CKPT" --out "$OUT" --workers 4
python tools/convert/convert.py --verify "$OUT" --checkpoint "$CKPT" --workers 4
cmake --preset release -DBASALT_MODELS=mistral5 -DBUILD_TESTING=ON
cmake --build --preset release
ctest --test-dir build --no-tests=error -R '^mistral5_(kernels_parity|vision_test)$' --output-on-failure
```

Run a **fresh, separate** server; this writes a new config in a temporary working directory. Example for two
peer GPUs and a short smoke context. Keep the checkout path as your current working directory.

```bash
export OUT
RUN=$(mktemp -d)
python - "$RUN/server.json" <<'PY'
import json, os, sys
from pathlib import Path
entry = {"alias":"m", "model":str(Path(os.environ["OUT"]).resolve()), "gpu":"0,1", "gpu-mode":"peer",
         "vision":"dynamic", "spec":4, "max-context":4096, "kv":"fp8"}
Path(sys.argv[1]).write_text(json.dumps({"version":2,"models":[entry],"server":{"host":"127.0.0.1","port":18080}}))
PY
bin/basalt serve --config "$RUN/server.json"
```

In another shell with Pillow, run the two requests. The second presents a generated number card and does not
include the answer in the prompt. This tests loading, actual image input and decoding, not general accuracy.

```bash
python - <<'PY'
import base64, io, json, re, urllib.request
from PIL import Image, ImageDraw, ImageFont

base = "http://127.0.0.1:18080"
def ask(content):
    payload = {"model":"m","messages":[{"role":"user","content":content}],
               "temperature":0,"max_tokens":512,"reasoning_effort":"low"}
    req=urllib.request.Request(base+"/v1/chat/completions",json.dumps(payload).encode(),{"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=240) as r:
        return json.load(r)["choices"][0]["message"]["content"] or ""

text = ask("What is 17 plus 25? Reply with digits.")
assert re.search(r"(?<!\d)42(?!\d)", text), text
im=Image.new("RGB",(300,110),"white")
ImageDraw.Draw(im).text((12,10),"7316",font=ImageFont.load_default(size=70),fill="black")
buf=io.BytesIO(); im.save(buf,format="PNG")
uri="data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode()
ocr=ask([{"type":"text","text":"Read the digits in this picture."},
         {"type":"image_url","image_url":{"url":uri}}])
assert re.search(r"(?<!\d)7316(?!\d)", ocr), ocr
print("Text and image passed:", text.strip(), "|", ocr.strip())
PY
curl -fsS 'http://127.0.0.1:18080/metrics?format=prometheus' |
  awk '/^basalt_draft_position_offered_total[{ ]/ && $NF+0>0 {seen=1; print} END {exit !seen}'
```

Require both correct answers, startup logging `MTP drafts`, and a **positive offered** count on this fresh
instance. Zero or absent means drafting has not been demonstrated. Keep the two replies, load log, metrics,
pack bytes and hashes, engine revision and build flags together.

### Cross-chunk image and dense GPU parity

`mistral5_kernels_parity` compares dense native MXFP8 and cuBLAS BF16 products against an independent FP64 dot product
on the same exactly representable inputs (including a short tail). It separately prints max absolute and relative L2
error caused by rounding non-exact BF16 activations; this is a diagnostic, not a quality threshold.

Generate the encoder fixture before starting a server that uses the same GPUs. The 756 × 588 picture is 27 × 21
merged cells (2,268 encoder patches, or 220 past the 2,048-row chunk); all digits are drawn in the tail region.
Using the same pack on both builds, check the offline encoder's output and the server's actual answer:

```bash
CASE_RUN=$(mktemp -d)
python tools/mistral5_vision_gate.py --make --images "$CASE_RUN/images"
mkdir -p "$CASE_RUN/trace"
build/mistral5_vision_parity "$OUT" "$CASE_RUN/trace" "$CASE_RUN/images/chunk_tail_digits.png"
python - "$CASE_RUN/trace" <<'PY'
import sys
from pathlib import Path
import numpy as np
root = Path(sys.argv[1])
image = np.load(root / "img0.planar.npy")
rows = np.load(root / "img0.rows.npy")
assert image.shape == (3, 588, 756), image.shape
assert rows.shape == (567, 3072) and np.isfinite(rows).all(), rows.shape
PY
```

With the test server running, use the same `$CASE_RUN`. Require the recorded tail case (not just a general pass):

```bash
python tools/mistral5_vision_gate.py --base http://127.0.0.1:18080 --images "$CASE_RUN/images" --out "$CASE_RUN/answers.json"
python -c 'import json,sys; item=json.load(open(sys.argv[1]))["chunk_tail_digits.png"]; assert item["ok"], item["answer"]; print(item["answer"])' "$CASE_RUN/answers.json"
```

The expected digits are `42071`. File generation and the C++ plan were checked on CPU; neither the dense parity
nor this picture's encoder/HTTP result has been run on a GPU yet.

## Phase 2: quality and resource validation

First isolate the native vision change: use the **same** newly converted MXFP8 pack in both engines. Baseline
`61c78f97f65e41d86ab78c991a51f4d0b3b8fa72` expands that pack's vision weights to BF16 just before GEMM;
the candidate uses native projections. Then, to measure the pack format change, use one engine and compare both packs made
from the **same Blackfrost revision**. For each ABBA on one machine keep context, KV, power limit, expert placement,
images, seed, concurrency and warmup fixed; keep all raw runs. Test small and large images and a text-only control;
time encoder-only and time to first text separately. Compare encoder rows against a float32 oracle and check MTP off/on,
representative chart and OCR pairs, teacher-forced KLD/top-1 or a held-out task set, and draft acceptance. The repository's
`tools/mistral5_vision_gate.py --make --images DIR` and
`--base http://127.0.0.1:18080 --images DIR --out OUTPUT.json` exercise labelled vision cases.
Measure pack bytes (all parts), steady and peak host RSS, per-card peak VRAM, time to first text, generated
tokens/s, and image latency separately. The original model's published quality numbers are not the baseline
for this fine-tune. Do not promote this fork default upstream on synthetic evidence alone.
