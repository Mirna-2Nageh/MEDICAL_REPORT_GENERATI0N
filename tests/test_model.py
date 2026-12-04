import tempfile
import unittest

import torch

from src.artifacts import (
    validate_vocabulary,
    load_verified_model,
    build_model,
    SPECIAL_TOKENS,
)
from src.model import Tokenizer


class ArtifactTests(unittest.TestCase):

    def test_valid_vocabulary(self):
        mapping = dict(SPECIAL_TOKENS)

        self.assertEqual(
            validate_vocabulary(mapping, expected_size=4),
            mapping,
        )

    def test_wrong_vocabulary_size(self):
        with self.assertRaises(ValueError):
            validate_vocabulary(SPECIAL_TOKENS)

    def test_duplicate_token_ids(self):
        mapping = dict(SPECIAL_TOKENS)
        mapping["<EOS>"] = 2

        with self.assertRaises(ValueError):
            validate_vocabulary(mapping, expected_size=4)

    def test_wrong_special_token_mapping(self):
        mapping = dict(SPECIAL_TOKENS)
        mapping["<EOS>"] = 2
        mapping["<SOS>"] = 3

        with self.assertRaises(ValueError):
            validate_vocabulary(mapping, expected_size=4)

    def test_missing_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_verified_model(directory)

    def test_invalid_token_id_type(self):
        mapping = dict(SPECIAL_TOKENS)
        mapping["<PAD>"] = False

        with self.assertRaises(ValueError):
            validate_vocabulary(mapping, expected_size=4)


    def test_checksum_mismatch(self):
        from pathlib import Path
        import json

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            (root / "medical_report_model.pt").write_bytes(
                b"synthetic-test-artifact"
            )

            (root / "word2idx.json").write_text("{}")

            (root / "manifest.json").write_text(
                json.dumps({
                    "medical_report_model.pt": "0" * 64,
                    "word2idx.json": "0" * 64,
                })
            )

            with self.assertRaisesRegex(
                ValueError, "checksum mismatch"
            ):
                load_verified_model(root)


class ArchitectureTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        torch.manual_seed(42)

        mapping = dict(SPECIAL_TOKENS)

        for i in range(4, 1810):
            mapping[f"synthetic_token_{i}"] = i

        cls.tokenizer = Tokenizer(mapping)
        cls.model = build_model(cls.tokenizer).eval()

    def test_visual_encoder(self):
        image = torch.randn(1, 3, 512, 512)

        with torch.inference_mode():
            features = self.model.cnn_encoder(image)

        self.assertEqual(features.shape, (1, 49, 512))
        self.assertTrue(torch.isfinite(features).all())

    def test_transformer_encoder(self):
        features = torch.randn(1, 49, 512)

        with torch.inference_mode():
            encoded = self.model.transformer_encoder(features)

        self.assertEqual(encoded.shape, (1, 49, 512))
        self.assertTrue(torch.isfinite(encoded).all())

    def test_decoder(self):
        encoded = torch.randn(1, 49, 512)
        tokens = torch.tensor([[2, 4, 5, 6]])

        with torch.inference_mode():
            logits = self.model.decoder(tokens, encoded)

        self.assertEqual(logits.shape, (1, 4, 1810))
        self.assertTrue(torch.isfinite(logits).all())

    def test_causal_mask(self):
        mask = self.model.decoder.make_causal_mask(4)

        expected = torch.triu(
            torch.ones(4, 4, dtype=torch.bool),
            diagonal=1,
        )

        self.assertTrue(torch.equal(mask, expected))

    def test_causal_attention(self):
        encoded = torch.randn(1, 49, 512)

        first = torch.tensor([[2, 4, 5, 6]])
        second = torch.tensor([[2, 4, 7, 8]])

        with torch.inference_mode():
            a = self.model.decoder(first, encoded)
            b = self.model.decoder(second, encoded)

        self.assertTrue(
            torch.allclose(
                a[:, :2],
                b[:, :2],
                atol=1e-5,
                rtol=1e-5,
            )
        )

    def test_beam_search_execution(self):
        image = torch.randn(3, 512, 512)

        result = self.model.generate(
            image,
            max_length=5,
            beam_width=3,
            device="cpu",
        )

        self.assertIsInstance(result, str)

    def test_tokenizer_decoding(self):
        result = self.tokenizer.decode([2, 4, 5, 3])

        self.assertEqual(
            result,
            "synthetic_token_4 synthetic_token_5",
        )


if __name__ == "__main__":
    unittest.main()
