"""Reranking cross-encoder. Substitui o LLM-as-judge (lento, não-determinístico).

Todos os backends degradam para "ordem do RRF" se o modelo/lib falhar — nunca
rebentam o pipeline por causa de um reranker em falta.
"""
import os
import logging

import config

log = logging.getLogger(__name__)

_flashrank_ranker = None
_st_ranker = None

# Cross-encoders têm janela curta (~512 tok); truncar o chunk mantém a latência baixa.
_MAX_CHARS = 2000


def _get_flashrank():
    global _flashrank_ranker
    if _flashrank_ranker is None:
        from flashrank import Ranker
        cache = os.path.join(config.CACHE_DIR, "flashrank")
        os.makedirs(cache, exist_ok=True)
        log.info("  Reranker: flashrank '%s'", config.RERANKER_MODEL)
        _flashrank_ranker = Ranker(model_name=config.RERANKER_MODEL, cache_dir=cache)
    return _flashrank_ranker


def _get_st():
    global _st_ranker
    if _st_ranker is None:
        from sentence_transformers import CrossEncoder
        log.info("  Reranker: %s (%s)", config.ST_RERANKER_MODEL, config.ST_RERANKER_DEVICE)
        _st_ranker = CrossEncoder(
            config.ST_RERANKER_MODEL, device=config.ST_RERANKER_DEVICE, max_length=512
        )
    return _st_ranker


def _rerank_flashrank(question, chunks, top_k):
    from flashrank import RerankRequest
    passages = [{"id": i, "text": c["text"][:_MAX_CHARS]} for i, c in enumerate(chunks)]
    results = _get_flashrank().rerank(RerankRequest(query=question, passages=passages))
    out = []
    for r in results[:top_k]:
        c = chunks[r["id"]]
        c["rerank_score"] = float(r["score"])
        out.append(c)
    return out


def _rerank_st(question, chunks, top_k):
    scores = _get_st().predict([(question, c["text"][:_MAX_CHARS]) for c in chunks])
    for c, s in zip(chunks, scores):
        c["rerank_score"] = float(s)
    return sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)[:top_k]


def rerank(question: str, chunks: list[dict], top_k: int) -> list[dict]:
    backend = config.RERANKER_BACKEND
    if not chunks or backend in ("none", "llm"):   # "llm" é tratado em retrieval.py
        return chunks[:top_k]
    try:
        if backend == "flashrank":
            return _rerank_flashrank(question, chunks, top_k)
        if backend == "sentence_transformers":
            return _rerank_st(question, chunks, top_k)
        log.warning("Backend de reranker desconhecido: %s", backend)
    except Exception as e:
        log.warning("Reranker '%s' indisponível (%s) — a manter ordem do RRF", backend, e)
    return chunks[:top_k]
