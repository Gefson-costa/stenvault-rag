# CloudVault RAG — Hybrid Codebase Navigator

A **Retrieval-Augmented Generation** system that lets you ask questions about a codebase in natural language and get accurate, source-cited answers — running entirely on local hardware.

Built to navigate [CloudVault](https://github.com/Gefson-costa/cloudvault) (180K+ lines, post-quantum cryptography), but works with any TypeScript/JavaScript/Python project.

## Why This Exists

CloudVault has complex cryptographic flows spanning dozens of files. Instead of relying on a cloud AI service that could disappear or change pricing, this RAG system runs **100% locally** using Ollama — providing codebase knowledge that's always available, private, and free.

## Architecture

```
Question (PT or EN)
│
├── 0. Language detection + translation (skips if already English)
│
├── 1. Vector search (ChromaDB + nomic-embed-text)
│      Semantic similarity — finds conceptually related code
│
├── 2. BM25 search (full corpus)
│      Lexical matching — finds exact keyword matches
│
├── 3. Reciprocal Rank Fusion (RRF)
│      Combines both rankings with configurable alpha weighting
│
├── 4. LLM Reranker (batch mode, optional)
│      DeepSeek R1 scores relevance of top candidates in batches
│
└── 5. Answer generation
       DeepSeek R1 synthesizes answer from top chunks, citing file + line
```

### Key Design Decisions

| Decision | Why |
|----------|-----|
| **Hybrid search (vector + BM25)** | Vector alone misses exact function names; BM25 alone misses semantic similarity. RRF combines the best of both |
| **BM25 on full corpus** | Not just on vector results — ensures lexical matches aren't filtered out by semantic search |
| **Batch reranking** | One LLM call per batch of 5 chunks instead of one per chunk — 5x fewer API calls |
| **VRAM management** | Swaps embedding model and LLM in/out of GPU memory — runs on 4GB VRAM GPUs |
| **Hardware profiles** | `low` (4GB VRAM, 7B model, no reranker) and `high` (8GB+, 14B model, reranker enabled) |
| **Disk cache** | Caches embeddings and translations to avoid redundant GPU work |
| **Semantic chunking** | Splits code at function/class boundaries, not arbitrary line counts |

## Hardware Requirements

| Profile | VRAM | Model | Reranker | Speed |
|---------|------|-------|----------|-------|
| `low` | 4GB | DeepSeek R1 7B | Off | ~30s per question |
| `high` | 8GB+ | DeepSeek R1 14B | On | ~60s per question |

## Setup

```bash
# 1. Install Ollama (https://ollama.com)
ollama pull deepseek-r1:7b
ollama pull nomic-embed-text

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Index your codebase (one-time, ~10 min)
python index_codebase.py              # Uses default path from config.py
python index_codebase.py /path/to/project  # Or specify a path

# 4. Verify the index
python diagnostico-index.py           # Shows stats, distribution, sanity checks

# 5. Ask questions
python ask.py "How does file encryption work?"
python ask.py                          # Interactive REPL mode
```

## Configuration

Edit `config.py`:

```python
PROFILE = "low"    # "low" for 4GB VRAM, "high" for 8GB+
# PROJECT_ROOT defaults to ../vault, or set RAG_PROJECT_ROOT env var
```

All parameters (model names, chunk sizes, fusion weights, cache settings) are centralized in `config.py`.

## Files

| File | Purpose |
|------|---------|
| `ask.py` | Main RAG pipeline — search, fuse, rerank, answer |
| `index_codebase.py` | Indexes a codebase into ChromaDB with semantic chunking |
| `diagnostico-index.py` | Diagnostic tool — verifies index health, finds duplicates, tests embeddings |
| `config.py` | All configuration in one place (hardware profile, models, paths, parameters) |

## Part of the CloudVault Ecosystem

| Project | Purpose |
|---------|---------|
| [CloudVault](https://github.com/Gefson-costa/cloudvault) | Zero-knowledge encrypted cloud storage (180K+ lines) |
| **CloudVault RAG** (this repo) | Navigate and query the codebase locally |
| [CloudVault Audit](https://github.com/Gefson-costa/cloudvault-audit) | Automated security audit pipeline with AST parsing |
