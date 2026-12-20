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
mapped RAM (or VRAM on the existing fallback). The vision host staging holds packed matrices, the GPU double
buffers stage packed layers, and one reusable BF16 scratch holds the active attention matrix or the current
MLP pair. It does not expand the vocabulary or the entire tower. VRAM savings depend on placement and scratch;
actual Blackfrost file size, resident host RAM, peak VRAM, throughput, image latency, MTP acceptance, and text/vision
quality have **not** been measured here.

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

## Phase 2: quality and resource validation

Build the previous and candidate packs from the **same Blackfrost revision**. Use the candidate engine for both,
then compare with identical context, KV, power limit, expert placement, inputs, seed, concurrency and warmup;
run A/B/B/A and retain individual runs. Check MTP off/on, representative chart and OCR pairs, teacher-forced
KLD/top-1 or a held-out task set, and draft acceptance. The repository's
`tools/mistral5_vision_gate.py --make --images DIR` and
`--base http://127.0.0.1:18080 --images DIR --out OUTPUT.json` exercise labelled vision cases.
Measure pack bytes (all parts), steady and peak host RSS, per-card peak VRAM, time to first text, generated
tokens/s, and image latency separately. The original model's published quality numbers are not the baseline
for this fine-tune. Do not promote this fork default upstream on synthetic evidence alone.
