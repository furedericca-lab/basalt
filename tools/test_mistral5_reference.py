"""Model-free tests of the optional PyTorch Mistral 5 reference."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


@unittest.skipUnless(importlib.util.find_spec("torch"), "the optional reference needs PyTorch")
class TestMistral5Reference(unittest.TestCase):
    def setUp(self):
        import mistral5_reference as reference

        self.ref = reference
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = pathlib.Path(td.name)
        codes = np.array([0x7e, 0xfe, 0x38, 0xc0, 0x30, 0x01, 0x81, 0x00], dtype=np.uint8)
        values = np.array([448, -448, 1, -2, .5, 2**-9, -2**-9, 0], dtype=np.float32)
        exponents = np.arange(-8, 16).reshape(3, 2, 4)
        packed = np.empty((3, 2, 132), np.uint8)
        packed[..., :4] = exponents + 127
        packed[..., 4:] = np.tile(codes, 16)
        self.want = np.ldexp(np.tile(values, 4), exponents[..., None]).reshape(3, 256).astype(np.float32)
        self.mx = packed.tobytes()
        self.bf16 = (self.want.view(np.uint32) >> 16).astype("<u2").tobytes()

    def pack(self, kind: str):
        from model_file import ModelWriter

        ty, raw = (46, self.mx) if kind == "MXFP8" else (30, self.bf16)
        offset = 64   # leading bytes make incorrect section/tensor/row offsets fail visibly
        p = self.root / (kind + ".basalt")
        w = ModelWriter(str(p))
        w.add_bytes("gguf", bytes(offset) + raw)
        w.add_bytes("experts", b"\0")
        w.add_bytes("experts.layout", b"# no expert rows\n")
        w.add_bytes("meta", json.dumps({
            "gguf_kv": {},
            "tensors": {"token_embd": {"type": kind, "type_id": ty, "shape": [256, 3],
                                       "offset": offset, "bytes": len(raw)}},
        }).encode())
        w.close()
        return self.ref.PackWeights(str(p))

    def test_mxfp8_and_legacy_bf16_read_only_requested_rows(self):
        ids = [2, 0, 2]   # reorder, repeat, and never touch row 1
        for kind, stride in (("MXFP8", 264), ("BF16", 512)):
            with self.subTest(kind=kind):
                w = self.pack(kind)
                real_map = w.gmap
                queries = []

                class TrackedMap:
                    size = real_map.size

                    def __getitem__(self, key):
                        queries.append((key.start, key.stop))
                        return real_map[key]

                w.gmap = TrackedMap()
                out = w.embed_rows(iter(ids))
                self.assertEqual(out.dtype, self.ref.torch.float32)
                np.testing.assert_array_equal(out.numpy(), self.want[ids])
                off = w.goff + w.tens["token_embd"]["offset"]
                self.assertEqual(queries, [(off + i * stride, off + (i + 1) * stride) for i in ids])
                self.assertEqual(tuple(w.embed_rows([]).shape), (0, 256))

    def test_invalid_type_shape_span_and_indices_fail_clearly(self):
        w = self.pack("MXFP8")
        good = dict(w.tens["token_embd"])
        for bad in ({"type_id": 30}, {"shape": [255, 3]}, {"shape": [256]}, {"offset": -1},
                    {"offset": w.gsize}, {"bytes": good["bytes"] - 1}):
            with self.subTest(metadata=bad):
                w.tens["token_embd"] = {**good, **bad}
                with self.assertRaisesRegex(ValueError, "token_embd:"):
                    w.embed_rows([0])
        w.tens["token_embd"] = good
        for bad in (-1, 3):
            with self.assertRaisesRegex(ValueError, "token ID outside vocabulary"):
                w.embed_rows([bad])

    def test_checkpoint_uses_original_bf16_prompt_and_draft_embedding(self):
        from test_checkpoint_mistral5 import convert, make_release

        if importlib.util.find_spec("regex") is None:
            self.skipTest("the fixture converter needs regex")
        ckpt, pack = self.root / "checkpoint", self.root / "new.basalt"
        make_release(ckpt, np.random.default_rng(51))
        proc = convert(ckpt, pack)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        ids = [276, 4, 276]
        packed = self.ref.PackWeights(str(pack))
        source = self.ref.CheckpointWeights(str(ckpt), str(pack))
        source_rows = np.concatenate([source.ck.values("tok_embeddings.weight", (i, i + 1)) for i in ids])
        np.testing.assert_array_equal(source.embed_rows(ids).numpy(), source_rows)
        self.assertFalse(np.array_equal(packed.embed_rows(ids).numpy(), source_rows))
        # Regular forward and the drafter both go through the same checked row loader.
        torch = self.ref.torch
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            model = self.ref.Reference(packed)
            cache = self.ref.Cache(model.c)
            logits, hidden = model.forward(ids, cache, return_hidden=True)
            draft, draft_hidden = model.mtp_step(ids[-1:], hidden[-1:], cache)
            self.assertEqual(tuple(logits.shape), (len(ids), model.c.vocab))
            self.assertEqual(tuple(draft.shape), (1, model.c.vocab))
            for out in (logits, hidden, draft, draft_hidden):
                self.assertTrue(torch.isfinite(out).all().item())
        finally:
            torch.set_num_threads(threads)


if __name__ == "__main__":
    unittest.main()
