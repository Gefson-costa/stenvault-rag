# StenVault RAG

Local codebase search and Q&A over the StenVault codebase. Hybrid retrieval
(dense + BM25 + reciprocal rank fusion + cross-encoder rerank), plus an agentic
mode that navigates the code with `search`/`grep`/`read` tools. Runs entirely on
Ollama — no code leaves your machine.

> Part of the StenVault ecosystem — [stenvault](https://github.com/Gefson-costa/stenvault) · [stenvault-audit](https://github.com/Gefson-costa/stenvault-audit)

## Two ways to ask

**Classic (`ask.py`)** — one-shot retrieve → answer. Fast, deterministic.

```
Question
├── Multi-query rewrite (covers PT + EN; replaces the old translation step)
├── Vector search (ChromaDB + bge-m3, multilingual)   ┐
├── BM25 search (full corpus, built once)             ├─ Reciprocal Rank Fusion
├── (optional HyDE hypothetical-doc vector)           ┘
├── Cross-encoder rerank (flashrank, CPU)
└── Answer with file:line citations
```

**Agentic (`ask_agent.py`)** — a tool-calling model (qwen3) iterates: `search_code`,
`grep_code`, `read_file`. Better when a question needs following imports or reading
around a match. Tools are sandboxed to `PROJECT_ROOT`.

## Why these choices

- **bge-m3 embeddings** are multilingual, so a Portuguese query hits the index
  directly — no separate translation pass.
- **Cross-encoder reranker on CPU** replaces the old LLM-as-judge: deterministic,
  faster, and it doesn't fight the LLM for VRAM.
- **BM25 is built once and cached**, not rebuilt per query.
- **Chunks carry a `file + parent-symbol` header** (cheap substitute for Anthropic's
  Contextual Retrieval — no per-chunk LLM call at index time).
- **qwen3 / qwen3.5** support tool-calling, which is what makes the agentic mode work.

## Setup

```bash
# 1. Models (Ollama — https://ollama.com)
ollama pull bge-m3          # embeddings (multilingual)
ollama pull qwen3:8b        # LLM + agent (low profile); qwen3.5:9b for high

# 2. Dependencies
pip install -r requirements.txt

# 3. Index (one-time; rebuilds the collection from scratch)
python index_codebase.py                 # default path from config.py
python index_codebase.py /path/to/project

# 4. Query
python ask.py "How does OPAQUE authentication work?"
python ask.py                            # interactive REPL
python ask_agent.py "Where are session tokens stored?"

# 5. Check retrieval quality
python evaluate.py                       # hit-rate against golden_set.json
python diagnostico-index.py              # index health stats
```

## Configuration

Everything lives in `config.py`: hardware `PROFILE` (`low` 4GB / `high` 8GB+),
model names, embedding prefixes, reranker backend, chunk size, fusion weights,
and the multi-query / HyDE / context-prepend toggles. Switching the embedding
model changes the vector dimension, so re-index after changing it.

## Files

| File | Purpose |
|------|---------|
| `config.py` | All configuration (profile, models, toggles) |
| `chunking.py` | Language-aware chunking + parent-symbol context |
| `retrieval.py` | Shared core: embed, vector, BM25, RRF, multi-query, HyDE, rerank |
| `reranker.py` | Pluggable cross-encoder reranker (flashrank / bge-reranker) |
| `index_codebase.py` | Builds the ChromaDB index (batched embeddings) |
| `ask.py` | Classic one-shot pipeline |
| `ask_agent.py` | Agentic mode (tool-calling loop) |
| `evaluate.py` | Retrieval hit-rate against a golden set |
| `diagnostico-index.py` | Index health diagnostics |

## Ecosystem

| Project | Purpose |
|---------|---------|
| [StenVault](https://github.com/Gefson-costa/stenvault) | Zero-knowledge encrypted cloud storage (open-source client) |
| **StenVault RAG** (this repo) | Local codebase search and Q&A |
| [StenVault Audit](https://github.com/Gefson-costa/stenvault-audit) | Automated security audit pipeline |
