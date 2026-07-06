"""Configuração central. Muda PROFILE conforme a VRAM disponível.

Decisões que não são óbvias no resto do código:
- bge-m3 (não nomic-embed-text): é multilingue, por isso a query PT vai directa ao
  índice sem passo de tradução. Trocar de modelo de embeddings obriga a re-indexar.
- Reranker é cross-encoder em CPU, não o LLM: determinístico e não disputa VRAM.
- qwen3* em vez de deepseek-r1: suportam tool-calling, requisito do modo agêntico.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get("RAG_DB_PATH", os.path.join(BASE_DIR, "codebase_db"))

# Overridable por CLI (index_codebase.py <path>) ou env RAG_PROJECT_ROOT.
PROJECT_ROOT = os.environ.get(
    "RAG_PROJECT_ROOT",
    os.path.abspath(os.path.join(BASE_DIR, "..", "Cloud", "vault")),
)

PROFILE = os.environ.get("RAG_PROFILE", "low")   # "low" 4GB | "high" 8GB+

_PROFILES = {
    "low": {
        "EMBED_MODEL": "bge-m3",
        "EMBED_QUERY_PREFIX": "",
        "EMBED_DOC_PREFIX": "",
        "LLM_MODEL": "qwen3:8b",
        "AGENT_MODEL": "qwen3:8b",
        "AGGRESSIVE_VRAM": True,           # swap LLM/embed dentro/fora da GPU entre passos
        "RERANKER_BACKEND": "flashrank",   # flashrank | sentence_transformers | llm | none
        "RERANKER_MODEL": "ms-marco-MultiBERT-L-12",   # variante multilingue do flashrank
        "VECTOR_TOP_N": 12,
        "BM25_TOP_N": 12,
        "RERANK_CANDIDATES": 15,
        "RERANK_TOP_K": 5,
        "USE_MULTIQUERY": True,
        "MULTIQUERY_N": 3,
        "USE_HYDE": False,                 # geração extra; não compensa em 4GB
    },
    "high": {
        "EMBED_MODEL": "bge-m3",
        "EMBED_QUERY_PREFIX": "",
        "EMBED_DOC_PREFIX": "",
        # Alternativa especializada em código (~4-5GB VRAM, precisa de prefixo na query):
        # "EMBED_MODEL": "manutic/nomic-embed-code",
        # "EMBED_QUERY_PREFIX": "Represent this query for searching relevant code: ",
        "LLM_MODEL": "qwen3.5:9b",
        "AGENT_MODEL": "qwen3.5:9b",
        "AGGRESSIVE_VRAM": False,
        "RERANKER_BACKEND": "flashrank",
        "RERANKER_MODEL": "ms-marco-MultiBERT-L-12",
        "VECTOR_TOP_N": 20,
        "BM25_TOP_N": 20,
        "RERANK_CANDIDATES": 25,
        "RERANK_TOP_K": 6,
        "USE_MULTIQUERY": True,
        "MULTIQUERY_N": 4,
        "USE_HYDE": True,
    },
}

_active = _PROFILES[PROFILE]
# Modelos aceitam override por env (testar com um embedder mais leve, trocar de LLM
# sem editar o perfil, etc.).
EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", _active["EMBED_MODEL"])
EMBED_QUERY_PREFIX = _active["EMBED_QUERY_PREFIX"]
EMBED_DOC_PREFIX = _active["EMBED_DOC_PREFIX"]
LLM_MODEL = os.environ.get("RAG_LLM_MODEL", _active["LLM_MODEL"])
AGENT_MODEL = os.environ.get("RAG_AGENT_MODEL", _active["AGENT_MODEL"])
AGGRESSIVE_VRAM = _active["AGGRESSIVE_VRAM"]
RERANKER_BACKEND = _active["RERANKER_BACKEND"]
RERANKER_MODEL = _active["RERANKER_MODEL"]
VECTOR_TOP_N = _active["VECTOR_TOP_N"]
BM25_TOP_N = _active["BM25_TOP_N"]
RERANK_CANDIDATES = _active["RERANK_CANDIDATES"]
RERANK_TOP_K = _active["RERANK_TOP_K"]
def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    return default if v is None else v.lower() in ("1", "true", "yes", "on")

# Toggle por env para A/B e para correr o eval sem chamadas LLM (mais rápido).
USE_MULTIQUERY = _env_bool("RAG_MULTIQUERY", _active["USE_MULTIQUERY"])
MULTIQUERY_N = _active["MULTIQUERY_N"]
USE_HYDE = _env_bool("RAG_HYDE", _active["USE_HYDE"])
USE_RERANKER = RERANKER_BACKEND != "none"   # compat com scripts antigos

# Só usados quando RERANKER_BACKEND == "sentence_transformers".
ST_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
ST_RERANKER_DEVICE = "cpu"                   # CPU liberta VRAM p/ o LLM

# Chunking. Tamanho em chars (~1000-1500 tokens) mantém funções inteiras.
CHUNK_STRATEGY = "auto"
CHUNK_MAX_CHARS = 1400
CHUNK_OVERLAP_CHARS = 160
PREPEND_CONTEXT = True   # cabeçalho file+símbolo por chunk; substituto barato do Contextual Retrieval

EXTENSIONS = [".py", ".js", ".ts", ".jsx", ".tsx", ".html", ".css", ".json", ".md"]
SKIP_DIRS = [
    "node_modules", ".git", "__pycache__", "dist", "venv", ".venv",
    ".next", "build", "coverage", "playwright-report", "test-results",
    ".turbo", ".cache",
    "i18n",   # tabelas de tradução (en/es/pt.ts): prosa que rouba queries NL a código
]
LANG_BY_EXT = {
    ".py": "python", ".js": "js", ".jsx": "js",
    ".ts": "ts", ".tsx": "ts", ".html": "html", ".md": "markdown",
}

FUSION_K = 60
FUSION_ALPHA = 0.5       # peso vetorial vs BM25

# Prior de ranking: num navegador de CÓDIGO, uma pergunta NL casa melhor com a
# prosa (whitepapers, docs, i18n) do que com o código terso. Estes ajustes
# empurram o código para cima e afundam traduções/conteúdo localizado. Aplicado
# depois do reranker (escalas comparáveis, [0,1]). Põe 0 para desligar.
CODE_EXTENSIONS = {".ts", ".tsx", ".js", ".jsx", ".py"}
CODE_BOOST = 0.20
DOC_EXTENSIONS = {".md", ".html", ".txt"}
DOC_PENALTY = 0.12               # prosa (whitepapers/docs) rouba queries NL
TEST_PENALTY = 0.12              # .test./.spec.: código, mas raramente a resposta
NOISE_PATH_SEGMENTS = ["i18n", "locales", "/messages/", "content/legal", "[locale]"]
NOISE_PENALTY = 0.30             # traduções/conteúdo localizado

CACHE_DIR = os.path.join(BASE_DIR, ".cache")
CACHE_ENABLED = True
BM25_CACHE = os.path.join(CACHE_DIR, "bm25_index.pkl")
