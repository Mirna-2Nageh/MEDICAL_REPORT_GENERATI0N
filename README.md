# Medical Vision-Language System

### Transformer-Based Medical Image Report Generation

An applied multimodal deep learning research project exploring automated chest X-ray report generation through convolutional visual feature extraction, transformer-based image encoding, and autoregressive language generation.

The project combines computer vision, natural language processing, attention mechanisms, sequence generation, and research evaluation within a unified vision-language architecture.

> Research and educational use only. This system is not clinically validated and must not be used for medical diagnosis or clinical decision-making.

## Engineering Objectives

- Develop a multimodal image-to-text architecture.
- Extract spatial visual representations from medical images.
- Integrate visual features with transformer-based language generation.
- Investigate transfer learning and selective backbone fine-tuning.
- Implement autoregressive decoding with beam search.
- Evaluate generated text using established NLP metrics.
- Separate model architecture from application and artifact management.

## System Architecture

```mermaid
flowchart TD
    A[Chest X-ray Image] --> B[EfficientNet-B4 Backbone]
    B --> C[Spatial Feature Pooling]
    C --> D[Visual Token Projection]
    D --> E[Transformer Encoder]
    F[Input Token Sequence] --> G[Token and Positional Embeddings]
    G --> H[Transformer Decoder]
    E --> H
    H --> I[Vocabulary Projection]
    I --> J[Beam Search Decoding]
    J --> K[Generated Report]
```

## Model Components

| Component | Configuration |
|---|---|
| Visual backbone | EfficientNet-B4 |
| Spatial feature grid | 7 x 7 |
| Visual tokens | 49 |
| Visual feature dimension | 1792 |
| Embedding dimension | 512 |
| Attention heads | 8 |
| Feed-forward dimension | 512 |
| Transformer encoder blocks | 1 |
| Transformer decoder blocks | 4 |
| Expected vocabulary size | 1810 |
| Positional embedding capacity | 100 |
| Decoding strategy | Beam search |

The decoder integrates masked self-attention and cross-attention over encoded visual representations.

The original architecture selectively freezes earlier CNN layers while retaining later layers for fine-tuning.

## Verified Architecture Complexity

The following parameter counts were measured directly from the extracted model implementation.

| Component | Parameters |
|---|---:|
| CNN Encoder | 18,466,632 |
| Transformer Encoder | 1,577,984 |
| Transformer Decoder | 12,424,978 |
| Total | 32,469,594 |
| Trainable | 20,197,382 |
| Frozen | 12,272,212 |

These counts describe the current architecture instantiated with a vocabulary size of 1810.

## Verified Tensor Contracts

| Stage | Output shape |
|---|---|
| Synthetic image input | [1, 3, 512, 512] |
| Visual encoder | [1, 49, 512] |
| Transformer encoder | [1, 49, 512] |
| Transformer decoder | [1, T, 1810] |

Architecture execution has been validated using synthetic inputs and randomly initialized weights.

These tests establish implementation-level correctness, not trained model performance.

## Research Methodology

The original research implementation explores:

- Medical image preprocessing.
- Report text cleaning and tokenization.
- Vocabulary construction.
- CNN-based visual feature extraction.
- Transformer encoder-decoder training.
- Autoregressive text generation.
- Beam search with length penalty.
- Text generation evaluation.

The original training notebook and Python research implementation are preserved for reference.

## Dataset Availability

The original research used Indiana chest X-ray
images and associated radiology reports.

The dataset CSV files are excluded from the
current repository snapshot. Researchers must
obtain authorized copies from the original
dataset provider and comply with its usage terms.

Notebook execution outputs have been cleared.
The experimental source code remains available.

## Historical Evaluation

The original research included training and language-generation evaluation. Historical outputs were cleared from the current repository snapshot.

These results are historical observations and have not been independently reproduced during the repository refactoring.

Text-overlap metrics must not be interpreted as clinical accuracy or factual correctness.

The original evaluation methodology requires further review, including BLEU weighting, vocabulary construction, dataset separation, and patient-level validation.

## Artifact Management

The original trained checkpoint and its exact vocabulary mapping are not distributed with this repository.

The refactored implementation includes an artifact loader that checks:

- Required artifact availability.
- SHA-256 checksum consistency.
- Vocabulary size.
- Unique and contiguous token IDs.
- Expected special-token assignments.
- Strict model state-dictionary compatibility.

Expected local artifact structure:

```
artifacts/
├── medical_report_model.pt
├── word2idx.json
└── manifest.json
```

The manifest must contain the expected SHA-256 checksums for the original checkpoint and vocabulary.

Checksum consistency alone does not establish artifact provenance. The manifest and vocabulary must originate from a trusted training-artifact source.

Reconstructing a vocabulary with the same number of tokens does not guarantee compatibility with trained embeddings.

The placeholder vocabulary utility has been removed to prevent misleading inference.

## Automated Validation

The refactored implementation passed 14 automated tests covering:

- Visual encoder execution.
- Transformer encoder execution.
- Transformer decoder execution.
- Tensor shapes and numerical stability.
- Causal attention masking.
- Causal attention behavior.
- Beam search execution.
- Tokenizer decoding.
- Vocabulary validation.
- Duplicate and invalid token ID rejection.
- Missing artifact handling.
- Artifact checksum mismatch rejection.

The tests do not require trained weights, medical images, GPU access, or pretrained weight downloads.

## Technology Stack

| Layer | Technologies |
|---|---|
| Deep Learning | PyTorch |
| Computer Vision | Torchvision, EfficientNet-B4 |
| NLP | NLTK, tokenization, vocabulary mapping |
| Multimodal Learning | Transformer encoder-decoder |
| Sequence Generation | Autoregressive decoding, beam search |
| Research | Jupyter Notebook, Pandas |
| Application | Streamlit |
| Testing | Python unittest |

## Repository Structure

```
.
├── src/
│   ├── __init__.py
│   ├── model.py
│   └── artifacts.py
├── tests/
│   └── test_model.py
├── app.py
├── generate_word2idx.py
├── requirements.txt
├── README.md
└── LICENSE
```

The repository also preserves the original research notebooks and training implementation.

## Getting Started

Python 3.10 is recommended.

```bash
git clone https://github.com/Mirna-2Nageh/MEDICAL_REPORT_GENERATI0N.git
cd MEDICAL_REPORT_GENERATI0N

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

For CPU-only environments, install the appropriate official PyTorch CPU packages.

The dependency versions reflect the local validation environment. A fresh environment installation has not yet been independently validated.

### Run Architecture Tests

```bash
python -m unittest discover -s tests -v
```

### Launch Research Interface

```bash
streamlit run app.py
```

The public interface presents the architecture and artifact availability status.

Medical report generation is intentionally disabled because the original trained artifacts are unavailable.

### Experimental Vocabulary Construction

The vocabulary construction utility is retained for future training experiments only.

Its output must not be used as a replacement for the vocabulary associated with an existing checkpoint.

## Limitations

- Original trained weights and exact vocabulary mapping are unavailable.
- Trained report generation has not been reproduced.
- Architecture tests use synthetic inputs and randomly initialized weights.
- Historical language-generation metrics require independent reproduction.
- Text-overlap metrics do not establish clinical correctness.
- Patient-level data separation and external validation remain unverified.
- Artifact checksum verification requires trusted provenance.
- The public interface does not provide active medical report generation.
- Clinical deployment readiness has not been established.

## License

See [LICENSE](LICENSE) for the repository license.

Third-party datasets, medical images, reports, and model artifacts may be subject to separate usage and redistribution restrictions.
