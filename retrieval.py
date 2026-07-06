"""Núcleo de retrieval partilhado por ask.py, ask_agent.py e evaluate.py.

Pontos que exigem atenção ao mexer:
- BM25 é construído uma vez e persistido; reconstruí-lo por query (como a v1)
  reprocessa o corpus inteiro a cada pergunta. invalidate_bm25() após re-indexar.
- Identidade de um chunk é file+line. text[:120] colide em imports/boilerplate.
- Ordem VRAM: descarrega-se o modelo que NÃO se vai usar a seguir antes de cada
  passo (before_embed/before_llm), senão os dois competem pelos 4GB.
"""
import os
import re
import json
import pickle
import hashlib
import logging

import chromadb
import ollama
from rank_bm25 import BM25Okapi

import config
import reranker

log = logging.getLogger(__name__)

_client = chromadb.PersistentClient(path=config.DB_PATH)
_collection = None


def get_collection():
    global _collection
    if _collection is None:                 # lazy: não rebenta antes de indexar
        _collection = _client.get_collection("code")
    return _collection


def _loaded_models() -> set[str]:
    try:
        return {m.model for m in ollama.ps().models}
    except Exception:
        return set()


def _unload(model: str):
    # Só descarrega se estiver MESMO carregado: senão ollama.generate carregava o
    # modelo (GBs) só para o largar — thrash a cada batch de indexação e a cada
    # variante de multi-query. ollama normaliza tags, daí o ":latest".
    if not config.AGGRESSIVE_VRAM:
        return
    loaded = _loaded_models()
    if model not in loaded and f"{model}:latest" not in loaded:
        return
    try:
        ollama.generate(model=model, prompt="", keep_alive=0)
    except Exception:
        pass


def before_embed():
    _unload(config.LLM_MODEL)


def before_llm():
    _unload(config.EMBED_MODEL)


def _cache_path(prefix: str, key: str) -> str:
    h = hashlib.md5(key.encode("utf-8")).hexdigest()
    d = os.path.join(config.CACHE_DIR, prefix)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{h}.json")


def _cache_get(prefix: str, key: str):
    if not config.CACHE_ENABLED:
        return None
    p = _cache_path(prefix, key)
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def _cache_set(prefix: str, key: str, value):
    if not config.CACHE_ENABLED:
        return
    with open(_cache_path(prefix, key), "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False)


def strip_think(raw: str) -> str:
    return re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()


def llm_chat(prompt: str, model: str | None = None, think: bool = False,
             temperature: float = 0.0) -> str:
    """Chat one-shot. think=False evita o raciocínio dos qwen3 em tarefas triviais."""
    model = model or config.LLM_MODEL
    before_llm()
    kwargs = dict(model=model,
                  messages=[{"role": "user", "content": prompt}],
                  options={"temperature": temperature})
    try:
        resp = ollama.chat(**kwargs, think=think)
    except Exception:                       # lib antiga sem 'think' ou modelo sem thinking
        resp = ollama.chat(**kwargs)
    return strip_think(resp["message"]["content"])


# Modelo entra na chave para que trocar de embedder invalide a cache automaticamente.
def _embed_key(text: str, prefix: str) -> str:
    return f"{config.EMBED_MODEL}::{prefix}::{text}"


def embed_query(text: str) -> list[float]:
    key = _embed_key(text, config.EMBED_QUERY_PREFIX)
    cached = _cache_get("embeddings", key)
    if cached:
        return cached
    before_embed()
    emb = ollama.embed(model=config.EMBED_MODEL,
                       input=config.EMBED_QUERY_PREFIX + text)["embeddings"][0]
    _cache_set("embeddings", key, emb)
    return emb


def embed_docs(texts: list[str]) -> list[list[float]]:
    """Embeda documentos em lote (indexação)."""
    before_embed()
    inputs = [config.EMBED_DOC_PREFIX + t for t in texts]
    return ollama.embed(model=config.EMBED_MODEL, input=inputs)["embeddings"]


_bm25 = None    # (BM25Okapi, docs) em memória


def _load_corpus() -> list[dict]:
    data = get_collection().get(include=["documents", "metadatas"])
    return [{"text": d, "file": m.get("file", ""), "line": m.get("line", 0),
             "symbol": m.get("symbol", ""), "language": m.get("language", "")}
            for d, m in zip(data["documents"], data["metadatas"])]


def get_bm25():
    """(BM25Okapi, docs). count() como chave de cache: se o índice mudou, reconstrói."""
    global _bm25
    if _bm25 is not None:
        return _bm25

    # Assinatura da cache: count sozinho colidia entre corpora/DBs com o mesmo
    # nº de chunks. Juntar DB + embedder fecha essa porta.
    sig = [get_collection().count(), config.DB_PATH, config.EMBED_MODEL]
    if config.CACHE_ENABLED and os.path.exists(config.BM25_CACHE):
        try:
            with open(config.BM25_CACHE, "rb") as f:
                cached = pickle.load(f)
            if cached.get("sig") == sig:
                _bm25 = (cached["bm25"], cached["docs"])
                return _bm25
        except Exception as e:
            log.warning("  BM25 cache inválida (%s) — a reconstruir", e)

    log.info("  BM25: a construir (%d chunks)", sig[0])
    docs = _load_corpus()
    bm25 = BM25Okapi([d["text"].lower().split() for d in docs])
    _bm25 = (bm25, docs)
    if config.CACHE_ENABLED:
        try:
            os.makedirs(config.CACHE_DIR, exist_ok=True)
            with open(config.BM25_CACHE, "wb") as f:
                pickle.dump({"sig": sig, "bm25": bm25, "docs": docs}, f)
        except Exception as e:
            log.warning("  Não persisti BM25: %s", e)
    return _bm25


def invalidate_bm25():
    global _bm25
    _bm25 = None
    try:
        os.remove(config.BM25_CACHE)
    except OSError:
        pass


def _new_chunk(d: dict) -> dict:
    return {"text": d["text"], "file": d["file"], "line": d["line"],
            "symbol": d.get("symbol", ""), "language": d.get("language", ""),
            "vector_score": 0.0, "bm25_score": 0.0, "rerank_score": 0.0}


def vector_search(query: str, n: int) -> list[dict]:
    res = get_collection().query(query_embeddings=[embed_query(query)], n_results=n)
    dists = res["distances"][0]
    if not dists:
        return []
    lo, hi = min(dists), max(dists)
    rng = (hi - lo) or 1.0                   # normaliza distância → score [0,1]
    out = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], dists):
        c = _new_chunk({"text": doc, **meta})
        c["vector_score"] = 1.0 - (dist - lo) / rng
        out.append(c)
    return out


def bm25_search(query: str, n: int) -> list[dict]:
    bm25, docs = get_bm25()
    scores = bm25.get_scores(query.lower().split())
    mx = max(scores) if len(scores) and max(scores) > 0 else 1.0
    out = []
    for i in sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:n]:
        c = _new_chunk(docs[i])
        c["bm25_score"] = float(scores[i]) / mx
        out.append(c)
    return out


def _key(c: dict) -> str:
    return f"{c['file']}::{c['line']}"


def reciprocal_rank_fusion(vector_chunks, bm25_chunks,
                           k=config.FUSION_K, alpha=config.FUSION_ALPHA):
    seen: dict[str, dict] = {}
    for rank, c in enumerate(vector_chunks):
        s = seen.setdefault(_key(c), {**c, "rrf_score": 0.0})
        s["rrf_score"] += alpha * (1.0 / (k + rank + 1))
        s["vector_score"] = max(s["vector_score"], c["vector_score"])
    for rank, c in enumerate(bm25_chunks):
        s = seen.setdefault(_key(c), {**c, "rrf_score": 0.0})
        s["rrf_score"] += (1 - alpha) * (1.0 / (k + rank + 1))
        s["bm25_score"] = max(s["bm25_score"], c["bm25_score"])
    return sorted(seen.values(), key=lambda x: x["rrf_score"], reverse=True)


def _merge_by_key(chunks: list[dict], score: str) -> list[dict]:
    """Une resultados de várias queries por file+line, ficando com o melhor score."""
    best: dict[str, dict] = {}
    for c in chunks:
        key = _key(c)
        if key not in best or c[score] > best[key][score]:
            best[key] = c
    return sorted(best.values(), key=lambda x: x[score], reverse=True)


def generate_query_variants(question: str, n: int) -> list[str]:
    """Reformulações da query (uma em inglês) — cobre PT/EN sem passo de tradução."""
    cached = _cache_get("multiquery", f"{n}::{question}")
    if cached:
        return cached
    prompt = (
        f"Rewrite the search query below into {n} alternative queries that help "
        f"find relevant CODE. Include at least one in English. Keep exact "
        f"identifiers/keywords. One query per line, nothing else.\n\nQuery: {question}"
    )
    variants = [l.strip(" -*\t") for l in llm_chat(prompt).splitlines() if l.strip()][:n]
    _cache_set("multiquery", f"{n}::{question}", variants)
    return variants


def hyde_document(question: str) -> str:
    """HyDE: um trecho de código hipotético embebe-se mais perto do código real
    do que a pergunta em linguagem natural."""
    cached = _cache_get("hyde", question)
    if cached:
        return cached
    doc = llm_chat(
        "Write a short, realistic code snippet (10-20 lines) that plausibly exists "
        "in a codebase and directly answers the question. Output ONLY code.\n\n"
        f"Question: {question}"
    )
    _cache_set("hyde", question, doc)
    return doc


def _llm_rerank(question, chunks, top_k, batch_size=5):
    before_llm()
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        frags = "".join(f"\n--- FRAGMENT {j+1} ---\n{c['text'][:500]}\n"
                        for j, c in enumerate(batch))
        raw = llm_chat(
            "Rate the relevance of each code fragment to the question. Reply ONLY "
            f"with 'NUMBER: SCORE' (0-10), one per line.\n\nQUESTION: {question}\n{frags}"
        )
        smap = {int(m.group(1)): min(float(m.group(2)), 10.0)
                for m in re.finditer(r"(\d+)\s*:\s*(\d+(?:\.\d+)?)", raw)}
        for j, c in enumerate(batch):
            c["rerank_score"] = smap.get(j + 1, 0.0) / 10.0
    return sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)[:top_k]


def rerank(question: str, chunks: list[dict], top_k: int) -> list[dict]:
    if config.RERANKER_BACKEND == "llm":
        return _llm_rerank(question, chunks, top_k)
    return reranker.rerank(question, chunks, top_k)


def _file_prior(chunk: dict) -> float:
    """Prior de tipo de ficheiro: código > testes > docs > tradução."""
    path = chunk["file"].replace("\\", "/").lower()
    ext = os.path.splitext(path)[1]
    prior = 0.0
    if ext in config.CODE_EXTENSIONS:
        prior += config.CODE_BOOST
    if ext in config.DOC_EXTENSIONS:
        prior -= config.DOC_PENALTY
    if ".test." in path or ".spec." in path:
        prior -= config.TEST_PENALTY
    if any(seg in path for seg in config.NOISE_PATH_SEGMENTS):
        prior -= config.NOISE_PENALTY
    return prior


def hybrid_retrieve(question: str, do_rerank: bool = True) -> list[dict]:
    """Vetorial (+multi-query +HyDE) ⊕ BM25 → RRF → rerank. Devolve top_k chunks."""
    queries = [question]
    if config.USE_MULTIQUERY:
        queries += generate_query_variants(question, config.MULTIQUERY_N)

    vec = []
    for q in queries:
        vec += vector_search(q, config.VECTOR_TOP_N)
    if config.USE_HYDE:
        vec += vector_search(hyde_document(question), config.VECTOR_TOP_N)
    vector_chunks = _merge_by_key(vec, "vector_score")

    bm = []
    for q in queries:
        bm += bm25_search(q, config.BM25_TOP_N)
    bm25_chunks = _merge_by_key(bm, "bm25_score")

    fused = reciprocal_rank_fusion(vector_chunks, bm25_chunks)
    if not do_rerank:
        return fused[:config.RERANK_TOP_K]

    # Reranka todos os candidatos, depois aplica o prior de tipo de ficheiro e
    # corta — assim um ficheiro de código logo abaixo do top sobe acima da prosa.
    cands = rerank(question, fused[:config.RERANK_CANDIDATES], config.RERANK_CANDIDATES)
    cands.sort(key=lambda c: c["rerank_score"] + _file_prior(c), reverse=True)
    return cands[:config.RERANK_TOP_K]
