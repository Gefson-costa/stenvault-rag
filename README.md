# StenVault RAG

Hybrid RAG system (vector + BM25 + reciprocal rank fusion) for navigating the StenVault codebase. Runs locally on Ollama — no code leaves your machine.

> Part of the StenVault ecosystem — [stenvault](https://github.com/Gefson-costa/stenvault) · [stenvault-audit](https://github.com/Gefson-costa/stenvault-audit)

## What this does

StenVault has complex cryptographic flows spanning dozens of files. This tool indexes the codebase and answers natural-language questions about it, citing specific files and line numbers. Supports Portuguese and English.

```
Question
│
├── Language detection + translation (skips if already English)
├── Vector search (ChromaDB + nomic-embed-text)
├── BM25 search (full corpus, independent of vector results)
├── Reciprocal Rank Fusion (configurable alpha)
├── LLM reranker (batch mode, optional)
└── Answer generation with file + line citations
```

Vector search alone misses exact function names. BM25 alone misses semantic similarity. RRF combines both rankings. The BM25 search runs on the full corpus rather than filtering vector results first — this prevents lexical matches from being silently dropped by semantic search.

## Design notes

The reranker batches 5 chunks per LLM call instead of one per chunk. On a 4GB VRAM GPU, this is the difference between usable and not.

VRAM management swaps the embedding model and LLM in and out of GPU memory. The `low` profile (4GB VRAM, DeepSeek R1 7B, no reranker) runs a question in ~30s. The `high` profile (8GB+, 14B model, reranker on) takes ~60s but produces better results.

Semantic chunking splits code at function/class boundaries. Embeddings and translations are cached to disk to avoid redundant GPU work.

## Setup

```bash
# 1. Install Ollama (https://ollama.com)
ollama pull deepseek-r1:7b
ollama pull nomic-embed-text

# 2. Install dependencies
pip install -r requirements.txt

# 3. Index the codebase (~10 min, one-time)
python index_codebase.py              # default path from config.py
python index_codebase.py /path/to/project

# 4. Verify
python diagnostico-index.py

# 5. Query
python ask.py "How does file encryption work?"
python ask.py                          # interactive REPL
```

## Configuration

All parameters live in `config.py` — model names, chunk sizes, fusion weights, cache settings, hardware profile (`low` or `high`). The project root defaults to `../vault` or the `RAG_PROJECT_ROOT` environment variable.

## Files

| File | Purpose |
|------|---------|
| `ask.py` | RAG pipeline — search, fuse, rerank, answer |
| `index_codebase.py` | Indexes codebase into ChromaDB with semantic chunking |
| `diagnostico-index.py` | Index health diagnostics — duplicates, embedding tests, stats |
| `config.py` | All configuration (hardware profile, models, paths, parameters) |

## Ecosystem

| Project | Purpose |
|---------|---------|
| [StenVault](https://github.com/Gefson-costa/stenvault) | Zero-knowledge encrypted cloud storage (open-source client) |
| **StenVault RAG** (this repo) | Local codebase search and Q&A |
| [StenVault Audit](https://github.com/Gefson-costa/stenvault-audit) | Automated security audit pipeline |
