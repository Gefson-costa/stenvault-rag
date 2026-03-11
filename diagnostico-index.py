"""
Diagnóstico completo do índice ChromaDB.

Mostra:
- Total de chunks e ficheiros
- Distribuição por extensão
- Tamanho médio/min/max dos chunks
- Chunks suspeitamente curtos
- Duplicados potenciais
- Teste de sanidade dos embeddings
- Ficheiros de auth/jwt/login
"""
import os
import sys
import logging
import chromadb
import ollama
from collections import Counter

import config

sys.stdout.reconfigure(encoding="utf-8")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def run_diagnostics():
    client = chromadb.PersistentClient(path=config.DB_PATH)

    try:
        collection = client.get_collection("code")
    except Exception:
        log.error("Collection 'code' não existe. Corre index_codebase.py primeiro.")
        sys.exit(1)

    total = collection.count()
    print(f"\n{'='*60}")
    print(f"  DIAGNÓSTICO DO ÍNDICE")
    print(f"{'='*60}")
    print(f"\n  Total de chunks indexados: {total}")

    if total == 0:
        print("  Índice vazio! Corre index_codebase.py primeiro.")
        return

    # Carrega tudo
    all_data = collection.get(include=["documents", "metadatas", "embeddings"])
    docs = all_data["documents"]
    metas = all_data["metadatas"]
    embeddings = all_data["embeddings"]

    # ─── Ficheiros únicos ─────────────────────────
    files = sorted(set(m["file"] for m in metas))
    print(f"  Ficheiros únicos: {len(files)}")

    # ─── Distribuição por extensão ────────────────
    ext_counter = Counter()
    for f in files:
        _, ext = os.path.splitext(f)
        ext_counter[ext or "(sem extensão)"] += 1

    print(f"\n  Distribuição por extensão:")
    for ext, count in ext_counter.most_common():
        print(f"    {ext:12s} — {count} ficheiros")

    # ─── Tamanho dos chunks ───────────────────────
    lengths = [len(doc) for doc in docs]
    line_counts = [doc.count("\n") for doc in docs]

    avg_len = sum(lengths) / len(lengths)
    avg_lines = sum(line_counts) / len(line_counts)

    print(f"\n  Tamanho dos chunks:")
    print(f"    Caracteres — min={min(lengths)}, max={max(lengths)}, avg={avg_len:.0f}")
    print(f"    Linhas     — min={min(line_counts)}, max={max(line_counts)}, avg={avg_lines:.1f}")

    # ─── Chunks curtos (< 3 linhas) ──────────────
    short_chunks = [(doc, meta) for doc, meta in zip(docs, metas) if doc.count("\n") < 3]
    if short_chunks:
        print(f"\n  Chunks suspeitamente curtos (< 3 linhas): {len(short_chunks)}")
        for doc, meta in short_chunks[:5]:
            fname = meta["file"].replace("\\", "/").split("/")[-1]
            preview = doc.strip()[:80].replace("\n", " | ")
            print(f"    {fname} l.{meta['line']}: \"{preview}\"")
        if len(short_chunks) > 5:
            print(f"    ... e mais {len(short_chunks) - 5}")
    else:
        print(f"\n  Sem chunks suspeitamente curtos")

    # ─── Duplicados potenciais ────────────────────
    text_hashes = Counter()
    for doc in docs:
        h = doc.strip()[:200]
        text_hashes[h] += 1

    dupes = {k: v for k, v in text_hashes.items() if v > 1}
    if dupes:
        print(f"\n  Duplicados potenciais: {len(dupes)} textos repetidos")
        for text, count in list(dupes.items())[:3]:
            preview = text[:60].replace("\n", " | ")
            print(f"    ({count}x) \"{preview}...\"")
    else:
        print(f"\n  Sem duplicados detectados")

    # ─── Ficheiros auth/jwt/login ─────────────────
    print(f"\n  --- Ficheiros com 'auth', 'jwt', 'login' ou 'token' ---")
    auth_files = [
        f for f in files
        if any(x in f.lower() for x in ["auth", "jwt", "login", "token"])
    ]
    if auth_files:
        for f in auth_files:
            print(f"    {f}")
    else:
        print("    Nenhum encontrado")

    # ─── Teste de sanidade dos embeddings ─────────
    print(f"\n  --- Teste de sanidade dos embeddings ---")
    try:
        test_embed = ollama.embeddings(
            model=config.EMBED_MODEL, prompt="function login"
        )["embedding"]

        results = collection.query(query_embeddings=[test_embed], n_results=3)
        print(f"  Query teste 'function login' — top 3:")
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            fname = meta["file"].replace("\\", "/").split("/")[-1]
            preview = doc.strip()[:60].replace("\n", " | ")
            print(f"    dist={dist:.3f} | {fname} l.{meta['line']}: \"{preview}\"")

        # Verifica dimensão dos embeddings
        if embeddings and len(embeddings) > 0:
            dim = len(embeddings[0])
            print(f"\n  Dimensão dos embeddings: {dim}")

            # Verifica se há embeddings com valores suspeitos (todos zeros)
            zero_count = sum(1 for e in embeddings if all(v == 0.0 for v in e))
            if zero_count:
                print(f"  AVISO: {zero_count} embeddings com todos os valores a zero!")
            else:
                print(f"  Embeddings parecem saudáveis")

    except Exception as e:
        log.error("Erro no teste de embeddings: %s", e)
        print(f"  Ollama pode não estar a correr. Erro: {e}")

    # ─── Lista de ficheiros ───────────────────────
    print(f"\n  --- Todos os ficheiros indexados ({len(files)}) ---")
    for f in files:
        # Conta chunks por ficheiro
        count = sum(1 for m in metas if m["file"] == f)
        fname = f.replace("\\", "/")
        print(f"    [{count:3d} chunks] {fname}")

    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    run_diagnostics()
