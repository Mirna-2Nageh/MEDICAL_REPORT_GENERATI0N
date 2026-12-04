"""Research interface for medical vision-language experiments."""

import streamlit as st

st.set_page_config(
    page_title="Medical Vision-Language Research",
    layout="centered",
)

st.title("Medical Vision-Language System")

st.caption(
    "EfficientNet-B4 | Transformer Encoder-Decoder | Beam Search"
)

st.warning(
    "Research and educational use only. "
    "This system is not clinically validated "
    "and must not be used for medical diagnosis."
)

st.subheader("Model Architecture")

st.markdown("""
- EfficientNet-B4 visual feature extraction.
- 49 spatial visual tokens.
- Transformer-based visual encoding.
- Autoregressive text decoding with cross-attention.
- Beam search generation.
""")

st.subheader("Artifact Availability")

st.error(
    "Report generation is disabled in this public research interface. "
    "The original trained checkpoint and matching vocabulary "
    "are not distributed with the repository."
)

st.info(
    "A reconstructed or placeholder vocabulary cannot guarantee "
    "compatibility with the trained language decoder."
)

st.markdown(
    "The original research implementation and historical "
    "evaluation results are preserved in the repository."
)
