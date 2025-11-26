# Ontology-Enhanced Multimodal Music Similarity Framework

Research prototype of an ontology-enhanced multimodal transformer
framework for music similarity analysis and recommendation.

## Features

- PyTorch-based implementation.
- Modular audio, text, and metadata encoders.
- Transformer-based multimodal fusion with a simple gating mechanism.
- Contrastive training loop (NT-Xent loss).
- Evaluation utilities for precision, recall, F1, and MAP@K.
- Hooks for ontology-based re-ranking and FAISS-based retrieval.

This code is intended as a reference implementation accompanying a
journal article and a doctoral dissertation. It is not a production system.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
