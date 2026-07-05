"""RAG clássico: hybrid_retrieve → gera resposta em PT com citações file:line.

One-shot com resposta única. Para perguntas que exigem seguir imports ou saltar
entre ficheiros, usa ask_agent.py (loop com ferramentas grep/read).
"""
import sys
import logging

import config
import retrieval

sys.stdout.reconfigure(encoding="utf-8")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def answer(question: str) -> str:
    chunks = retrieval.hybrid_retrieve(question)

    for i, c in enumerate(chunks):
        fname = c["file"].replace("\\", "/").split("/")[-1]
        log.info("  [%d] %s:%d  v=%.2f bm25=%.2f rr=%.2f  %s",
                 i + 1, fname, c["line"], c["vector_score"], c["bm25_score"],
                 c["rerank_score"], c.get("symbol", "")[:40])

    context = "\n\n---\n\n".join(
        f"// {c['file']}:{c['line']}\n{c['text']}" for c in chunks
    )
    prompt = (
        "Responde em português com base APENAS no código abaixo. Cita os ficheiros "
        "e linhas relevantes (file:line). Se a resposta não estiver no código, di-lo.\n\n"
        f"CÓDIGO:\n{context}\n\nPERGUNTA: {question}"
    )
    return retrieval.llm_chat(prompt, think=False)


def _print(question: str):
    print("\n" + "=" * 60 + "\nRESPOSTA:\n" + "=" * 60)
    print(answer(question))


if __name__ == "__main__":
    log.info("Perfil: %s | LLM: %s | Reranker: %s",
             config.PROFILE, config.LLM_MODEL, config.RERANKER_BACKEND)

    if len(sys.argv) > 1:
        _print(" ".join(sys.argv[1:]))
        sys.exit(0)

    print("=" * 60)
    print(f"RAG interactivo | {config.PROFILE} | {config.LLM_MODEL}")
    print("Escreve a pergunta ('sair' para sair)")
    print("=" * 60)
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAdeus!")
            break
        if not q:
            continue
        if q.lower() in ("sair", "exit", "quit", "q"):
            break
        _print(q)
