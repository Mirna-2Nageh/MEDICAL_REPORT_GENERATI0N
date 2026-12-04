"""Strict artifact validation for research inference."""

import hashlib
import json
from pathlib import Path

import torch

from src.model import (
    Tokenizer,
    ImageEncoder,
    TransformerEncoderBlock,
    CaptionDecoder,
    ImageCaptioningModel,
)

EXPECTED_VOCAB_SIZE = 1810

SPECIAL_TOKENS = {
    "<PAD>": 0,
    "<UNK>": 1,
    "<SOS>": 2,
    "<EOS>": 3,
}


def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def validate_vocabulary(mapping, expected_size=EXPECTED_VOCAB_SIZE):
    if not isinstance(mapping, dict):
        raise ValueError("Vocabulary must be a dictionary")

    if len(mapping) != expected_size:
        raise ValueError("Vocabulary size mismatch")

    if any(
        not isinstance(k, str) or type(v) is not int
        for k, v in mapping.items()
    ):
        raise ValueError("Invalid vocabulary entries")

    if set(mapping.values()) != set(range(expected_size)):
        raise ValueError("Vocabulary IDs must be unique and contiguous")

    for token, index in SPECIAL_TOKENS.items():
        if mapping.get(token) != index:
            raise ValueError(f"Invalid special token: {token}")

    return mapping


def build_model(tokenizer):
    return ImageCaptioningModel(
        ImageEncoder(embed_dim=512),
        TransformerEncoderBlock(
            embed_dim=512,
            num_heads=8,
            ff_dim=512,
        ),
        CaptionDecoder(
            vocab_size=tokenizer.vocab_size,
            embed_dim=512,
            ff_dim=512,
            num_heads=8,
            max_len=100,
            num_layers=4,
        ),
        tokenizer,
    )


def load_verified_model(directory, device="cpu"):
    root = Path(directory)

    checkpoint = root / "medical_report_model.pt"
    vocabulary = root / "word2idx.json"
    manifest = root / "manifest.json"

    missing = [
        p.name
        for p in (checkpoint, vocabulary, manifest)
        if not p.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing original artifacts: " + ", ".join(missing)
        )

    metadata = json.loads(manifest.read_text())

    for path in (checkpoint, vocabulary):
        expected = metadata.get(path.name)

        if not isinstance(expected, str) or sha256(path) != expected:
            raise ValueError(f"Artifact checksum mismatch: {path.name}")

    mapping = validate_vocabulary(
        json.loads(vocabulary.read_text())
    )

    tokenizer = Tokenizer(mapping)

    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    model = build_model(tokenizer)
    model.load_state_dict(state, strict=True)

    return model.to(device).eval()
