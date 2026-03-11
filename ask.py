"""
RAG HÍBRIDO — Vetorial + BM25 (corpus inteiro) + Reranker em batch

Melhorias implementadas:
- BM25 corre sobre TODO o corpus (não só os resultados vetoriais)
- Cliente ChromaDB inicializado uma vez
- Reranker em batch (menos chamadas ao LLM)
- Cache de embeddings e respostas em disco
- Detecção de idioma (salta tradução se já for inglês)
- Modo REPL interactivo
- Logging em vez de print
- Perfil de hardware (low/high) com gestão de VRAM
"""
import sys
import os
import re
import json
import hashlib
import logging
import chromadb
import ollama
from rank_bm25 import BM25Okapi

import config

sys.stdout.reconfigure(encoding="utf-8")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─── ChromaDB (uma só vez) ────────────────────────
_client = chromadb.PersistentClient(path=config.DB_PATH)
_collection = _client.get_collection("code")


# ─── Gestão de VRAM ──────────────────────────────
def _unload_model(model: str):
    """Descarrega um modelo da VRAM (só em perfil AGGRESSIVE_VRAM)."""
    if not config.AGGRESSIVE_VRAM:
        return
    try:
        ollama.generate(model=model, prompt="", keep_alive=0)
        log.debug("  VRAM: descarregado %s", model)
    except Exception:
        pass


def _before_embed():
    """Chamado antes de usar o modelo de embeddings."""
    _unload_model(config.LLM_MODEL)


def _after_embed():
    """Chamado depois de usar o modelo de embeddings."""
    _unload_model(config.EMBED_MODEL)


def _before_llm():
    """Chamado antes de usar o LLM."""
    _unload_model(config.EMBED_MODEL)


def _after_llm():
    """Chamado depois de usar o LLM."""
    _unload_model(config.LLM_MODEL)


# ─── Cache em disco ───────────────────────────────
def _cache_path(prefix: str, key: str) -> str:
    h = hashlib.md5(key.encode()).hexdigest()
    d = os.path.join(config.CACHE_DIR, prefix)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{h}.json")


def _cache_get(prefix: str, key: str):
    if not config.CACHE_ENABLED:
        return None
    path = _cache_path(prefix, key)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def _cache_set(prefix: str, key: str, value):
    if not config.CACHE_ENABLED:
        return
    path = _cache_path(prefix, key)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False)


# ─── Utilidades ───────────────────────────────────
def clean_deepseek(raw: str) -> str:
    """Remove o bloco <think>...</think> do DeepSeek R1."""
    return re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()


def looks_english(text: str) -> bool:
    """Heurística simples: se >60% das palavras são ASCII, assume inglês."""
    words = text.split()
    if not words:
        return True
    ascii_words = sum(1 for w in words if w.isascii())
    return (ascii_words / len(words)) > 0.6


# ─── 0. Tradução PT → EN ─────────────────────────
def translate_to_english(question: str) -> str:
    """Traduz para inglês. Salta se a pergunta já parecer inglês."""
    if looks_english(question):
        log.info("  Query já parece inglês — tradução saltada")
        return question

    cached = _cache_get("translations", question)
    if cached:
        log.info("  Tradução encontrada em cache")
        return cached

    _before_llm()
    response = ollama.chat(
        model=config.LLM_MODEL,
        messages=[{
            "role": "user",
            "content": (
                "Translate the following question to English. "
                "Output ONLY the translation, nothing else.\n\n"
                f"Question: {question}"
            ),
        }],
        options={"temperature": 0},
    )
    translated = clean_deepseek(response["message"]["content"]).strip()
    result = translated if translated else question

    _cache_set("translations", question, result)
    # Não descarrega o LLM aqui — pode ser preciso logo a seguir
    return result


# ─── 1. Busca vetorial ────────────────────────────
def vector_search(question_en: str, n: int = config.VECTOR_TOP_N) -> list[dict]:
    """Busca semântica no ChromaDB."""
    cached_emb = _cache_get("embeddings", question_en)
    if cached_emb:
        embed = cached_emb
    else:
        _before_embed()
        embed = ollama.embeddings(
            model=config.EMBED_MODEL, prompt=question_en
        )["embedding"]
        _cache_set("embeddings", question_en, embed)
        _after_embed()

    results = _collection.query(query_embeddings=[embed], n_results=n)
    distances = results["distances"][0]

    max_d = max(distances) if distances else 1.0
    min_d = min(distances) if distances else 0.0
    rng = max_d - min_d if (max_d - min_d) > 0 else 1.0

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        distances,
    ):
        chunks.append({
            "text": doc,
            "file": meta.get("file", ""),
            "line": meta.get("line", 0),
            "vector_score": 1.0 - (dist - min_d) / rng,
            "bm25_score": 0.0,
            "rerank_score": 0.0,
        })
    return chunks


# ─── 2. BM25 sobre TODO o corpus ─────────────────
def get_all_chunks() -> list[dict]:
    """Carrega todos os chunks do ChromaDB para o BM25."""
    all_data = _collection.get(include=["documents", "metadatas"])
    chunks = []
    for doc, meta in zip(all_data["documents"], all_data["metadatas"]):
        chunks.append({
            "text": doc,
            "file": meta.get("file", ""),
            "line": meta.get("line", 0),
            "vector_score": 0.0,
            "bm25_score": 0.0,
            "rerank_score": 0.0,
        })
    return chunks


def bm25_search(
    question_en: str,
    corpus: list[dict],
    n: int = config.BM25_TOP_N,
) -> list[dict]:
    """BM25 sobre o corpus inteiro — encontra matches lexicais exactos."""
    tokenized_corpus = [c["text"].lower().split() for c in corpus]
    bm25 = BM25Okapi(tokenized_corpus)

    query_tokens = question_en.lower().split()
    scores = bm25.get_scores(query_tokens)

    max_score = max(scores) if max(scores) > 0 else 1.0
    for i, chunk in enumerate(corpus):
        chunk["bm25_score"] = float(scores[i]) / max_score

    return sorted(corpus, key=lambda x: x["bm25_score"], reverse=True)[:n]


# ─── 3. RRF Fusion ───────────────────────────────
def reciprocal_rank_fusion(
    vector_chunks: list[dict],
    bm25_chunks: list[dict],
    k: int = config.FUSION_K,
    alpha: float = config.FUSION_ALPHA,
) -> list[dict]:
    """Combina rankings vetorial e BM25 via Reciprocal Rank Fusion."""
    seen: dict[str, dict] = {}

    for rank, chunk in enumerate(vector_chunks):
        key = chunk["text"][:120]
        if key not in seen:
            seen[key] = chunk.copy()
            seen[key]["rrf_score"] = 0.0
        seen[key]["rrf_score"] += alpha * (1.0 / (k + rank + 1))

    for rank, chunk in enumerate(bm25_chunks):
        key = chunk["text"][:120]
        if key not in seen:
            seen[key] = chunk.copy()
            seen[key]["rrf_score"] = 0.0
        seen[key]["rrf_score"] += (1 - alpha) * (1.0 / (k + rank + 1))

    return sorted(seen.values(), key=lambda x: x["rrf_score"], reverse=True)


# ─── 4. Reranker em batch ────────────────────────
def llm_rerank(
    question: str,
    chunks: list[dict],
    top_k: int = config.RERANK_TOP_K,
    batch_size: int = config.RERANK_BATCH_SIZE,
) -> list[dict]:
    """
    Reranker em batch — avalia vários chunks por prompt.
    Muito mais rápido que 1 chamada por chunk.
    """
    log.info("  Reranking %d chunks (batches de %d)...", len(chunks), batch_size)

    _before_llm()

    for batch_start in range(0, len(chunks), batch_size):
        batch = chunks[batch_start : batch_start + batch_size]

        fragments = ""
        for j, chunk in enumerate(batch):
            fragments += (
                f"\n--- FRAGMENT {j+1} ---\n"
                f"{chunk['text'][:500]}\n"
            )

        prompt = (
            f"Rate the relevance of each code fragment below to answer the question.\n"
            f"For each fragment, reply with ONLY its number and score (0-10), one per line.\n"
            f"Format: FRAGMENT_NUMBER: SCORE\n"
            f"Example:\n1: 8\n2: 3\n3: 10\n\n"
            f"QUESTION: {question}\n"
            f"{fragments}\n"
            f"SCORES:"
        )

        response = ollama.chat(
            model=config.LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0},
        )

        raw = clean_deepseek(response["message"]["content"])
        log.debug("  Rerank batch raw: %s", repr(raw[:200]))

        # Parse scores do formato "N: score"
        score_map = {}
        for match in re.finditer(r"(\d+)\s*:\s*(\d+(?:\.\d+)?)", raw):
            frag_num = int(match.group(1))
            score = min(float(match.group(2)), 10.0)
            score_map[frag_num] = score

        for j, chunk in enumerate(batch):
            s = score_map.get(j + 1, 0.0)
            chunk["rerank_score"] = s / 10.0

    # Não descarrega o LLM — vai ser usado na resposta final
    reranked = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)
    return reranked[:top_k]


# ─── 5. Pipeline completo ────────────────────────
def hybrid_ask(question: str) -> str:
    """
    Pipeline:
    0. Traduz query PT→EN (se necessário)
    1. Vetorial  → top N semânticos
    2. BM25      → top N lexicais (corpus inteiro)
    3. RRF       → combina rankings
    4. Reranker  → filtra (se USE_RERANKER ligado no perfil)
    5. DeepSeek  → resposta final em PT
    """
    log.info("Pergunta: %s", question)
    log.info("Perfil: %s | LLM: %s | Reranker: %s | VRAM agressiva: %s",
             config.PROFILE, config.LLM_MODEL,
             config.USE_RERANKER, config.AGGRESSIVE_VRAM)

    # Passo 0 — Tradução (usa LLM)
    log.info("  0. Traduzindo query...")
    _before_llm()
    question_en = translate_to_english(question)
    log.info("     -> %s", question_en)

    # Descarrega LLM antes de embedar
    _after_llm()

    # Passo 1 — Vetorial (usa embed model)
    log.info("  1. Busca vetorial...")
    vector_results = vector_search(question_en)

    # Passo 2 — BM25 sobre TODO o corpus (sem GPU)
    log.info("  2. Busca BM25 (corpus inteiro)...")
    all_chunks = get_all_chunks()
    bm25_results = bm25_search(question_en, all_chunks)

    # Passo 3 — Fusion (sem GPU)
    log.info("  3. RRF Fusion...")
    fused = reciprocal_rank_fusion(vector_results, bm25_results)

    # Passo 4 — Reranker (usa LLM, só se o perfil permitir)
    if config.USE_RERANKER:
        log.info("  4. Reranking...")
        final_chunks = llm_rerank(
            question, fused[:config.RERANK_CANDIDATES], top_k=config.RERANK_TOP_K
        )
    else:
        log.info("  4. Reranker desligado (perfil %s) — a usar top %d do RRF",
                 config.PROFILE, config.RERANK_TOP_K)
        final_chunks = fused[: config.RERANK_TOP_K]

    # Mostra selecção
    log.info("  Chunks seleccionados:")
    for i, c in enumerate(final_chunks):
        fname = c["file"].replace("\\", "/").split("/")[-1]
        log.info(
            "    [%d] %s l.%d | v=%.2f bm25=%.2f rerank=%.2f",
            i + 1, fname, c["line"],
            c["vector_score"], c["bm25_score"], c["rerank_score"],
        )

    # Passo 5 — Resposta final (usa LLM)
    context = "\n\n---\n\n".join(
        f"// {c['file']} linha {c['line']}\n{c['text']}" for c in final_chunks
    )

    log.info("  5. Gerando resposta com %s...", config.LLM_MODEL)
    _before_llm()
    response = ollama.chat(
        model=config.LLM_MODEL,
        messages=[{
            "role": "user",
            "content": (
                f"Answer in Portuguese based ONLY on the code below.\n"
                f"If the answer is not in the code, say so.\n\n"
                f"CODE:\n{context}\n\n"
                f"QUESTION: {question}"
            ),
        }],
    )
    _after_llm()

    return clean_deepseek(response["message"]["content"])


# ─── MAIN ─────────────────────────────────────────
if __name__ == "__main__":
    log.info("Perfil activo: %s", config.PROFILE)

    # Modo single: python ask.py "pergunta aqui"
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        answer = hybrid_ask(question)
        print("\n" + "=" * 60)
        print("RESPOSTA:")
        print("=" * 60)
        print(answer)
        sys.exit(0)

    # Modo REPL interactivo
    print("=" * 60)
    print(f"RAG Interactivo | Perfil: {config.PROFILE} | LLM: {config.LLM_MODEL}")
    print("Escreve a tua pergunta (ou 'sair' para sair)")
    print("=" * 60)

    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAdeus!")
            break

        if not question:
            continue
        if question.lower() in ("sair", "exit", "quit", "q"):
            print("Adeus!")
            break

        answer = hybrid_ask(question)
        print("\n" + "=" * 60)
        print("RESPOSTA:")
        print("=" * 60)
        print(answer)
