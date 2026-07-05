"""Avaliação de retrieval contra um golden set.

Sem métrica não sabes se uma mudança melhorou ou piorou. Mede hit-rate: o
ficheiro esperado aparece no top-k recuperado? É barato (só retrieval, sem
gerar respostas) e determinístico, por isso serve para comparar configs A/B.

  python evaluate.py                 # usa golden_set.json
  python evaluate.py meu_set.json
"""
import os
import sys
import json
import logging

import config
import retrieval

sys.stdout.reconfigure(encoding="utf-8")   # consola Windows (cp1252) rebenta em '→'
logging.basicConfig(level=logging.WARNING, format="%(message)s")


def _hit(chunks: list[dict], expect_files: list[str]) -> bool:
    got = " ".join(c["file"].replace("\\", "/").lower() for c in chunks)
    return any(ef.lower() in got for ef in expect_files)


def run(golden_path: str):
    with open(golden_path, "r", encoding="utf-8") as f:
        golden = json.load(f)

    hits = 0
    print(f"\nGolden set: {golden_path}  ({len(golden)} perguntas)")
    print(f"Perfil: {config.PROFILE} | embed: {config.EMBED_MODEL} | "
          f"reranker: {config.RERANKER_BACKEND}\n" + "-" * 70)

    for item in golden:
        chunks = retrieval.hybrid_retrieve(item["question"])
        ok = _hit(chunks, item["expect_files"])
        hits += ok
        top = ", ".join(f"{os.path.basename(c['file'])}:{c['line']}" for c in chunks[:3])
        print(f"[{'HIT ' if ok else 'MISS'}] {item['question'][:55]:55s} → {top}")

    n = len(golden)
    print("-" * 70)
    print(f"Hit-rate@{config.RERANK_TOP_K}: {hits}/{n} = {hits / n:.0%}\n")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(config.BASE_DIR, "golden_set.json")
    if not os.path.isfile(path):
        print(f"Golden set não encontrado: {path}")
        sys.exit(1)
    run(path)
