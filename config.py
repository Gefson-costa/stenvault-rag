"""
Configuração centralizada do RAG.
Todos os parâmetros, paths e modelos num só sítio.

Muda PROFILE para "low" ou "high" conforme o teu hardware.
"""
import os

# ─── Paths ───────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "codebase_db")

# Muda isto para o root do projecto que queres indexar
# Pode ser overridden via CLI: python index_codebase.py <path>
PROJECT_ROOT = os.environ.get(
    "RAG_PROJECT_ROOT",
    os.path.abspath(os.path.join(BASE_DIR, "..", "vault")),
)

# ══════════════════════════════════════════════════
#  PERFIL DE HARDWARE — muda só esta linha
# ══════════════════════════════════════════════════
#  "low"  → 4GB VRAM (7B, sem reranker, gestão agressiva de VRAM)
#  "high" → 8GB+ VRAM (14B, reranker ligado, modelos sempre carregados)
PROFILE = "low"

# ─── Perfis ───────────────────────────────────────
_PROFILES = {
    "low": {
        "EMBED_MODEL": "nomic-embed-text",
        "LLM_MODEL": "deepseek-r1:7b",
        "AGGRESSIVE_VRAM": True,    # descarrega modelos entre passos
        "USE_RERANKER": False,      # reranker desligado (muitas chamadas LLM)
        "VECTOR_TOP_N": 10,
        "BM25_TOP_N": 10,
        "RERANK_CANDIDATES": 10,
        "RERANK_TOP_K": 5,
        "RERANK_BATCH_SIZE": 5,
    },
    "high": {
        "EMBED_MODEL": "nomic-embed-text",
        "LLM_MODEL": "deepseek-r1:14b",
        "AGGRESSIVE_VRAM": False,   # mantém modelos carregados
        "USE_RERANKER": True,       # reranker ligado
        "VECTOR_TOP_N": 15,
        "BM25_TOP_N": 15,
        "RERANK_CANDIDATES": 15,
        "RERANK_TOP_K": 5,
        "RERANK_BATCH_SIZE": 5,
    },
}

# ─── Aplica o perfil seleccionado ─────────────────
_active = _PROFILES[PROFILE]

EMBED_MODEL = _active["EMBED_MODEL"]
LLM_MODEL = _active["LLM_MODEL"]
AGGRESSIVE_VRAM = _active["AGGRESSIVE_VRAM"]
USE_RERANKER = _active["USE_RERANKER"]
VECTOR_TOP_N = _active["VECTOR_TOP_N"]
BM25_TOP_N = _active["BM25_TOP_N"]
RERANK_CANDIDATES = _active["RERANK_CANDIDATES"]
RERANK_TOP_K = _active["RERANK_TOP_K"]
RERANK_BATCH_SIZE = _active["RERANK_BATCH_SIZE"]

# ─── Parâmetros fixos (iguais em todos os perfis) ─
CHUNK_LINES = 40
CHUNK_OVERLAP = 5
EXTENSIONS = [
    ".py", ".js", ".ts", ".jsx", ".tsx",
    ".html", ".css", ".json", ".md",
]
SKIP_DIRS = [
    "node_modules", ".git", "__pycache__", "dist",
    "venv", ".venv", ".next", "build", "coverage",
    ".test.ts", ".test.js", "test",
]
FUSION_K = 60
FUSION_ALPHA = 0.5

# ─── Cache ────────────────────────────────────────
CACHE_DIR = os.path.join(BASE_DIR, ".cache")
CACHE_ENABLED = True
