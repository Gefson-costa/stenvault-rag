"""Indexa uma codebase no ChromaDB.

Recria a colecção do zero: a dimensão dos embeddings é fixada no primeiro insert,
por isso trocar de modelo (ex.: 768-dim → bge-m3 1024-dim) obriga a rebuild. Como
efeito lateral, elimina chunks órfãos de ficheiros que encolheram.
"""
import os
import sys
import logging

import chromadb
from tqdm import tqdm

import config
import chunking
import retrieval

sys.stdout.reconfigure(encoding="utf-8")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# Embedar em lote é a diferença entre indexar em minutos vs dezenas de minutos.
EMBED_BATCH = 64


def collect_files(root: str) -> list[str]:
    files = []
    for dirpath, _, filenames in os.walk(root):
        if any(skip in dirpath for skip in config.SKIP_DIRS):
            continue
        for fname in filenames:
            if any(fname.endswith(ext) for ext in config.EXTENSIONS):
                files.append(os.path.join(dirpath, fname))
    return files


def index_project(root: str) -> None:
    files = collect_files(root)
    if not files:
        log.warning("Nenhum ficheiro elegível em %s", root)
        return
    log.info("%d ficheiros a indexar em %s", len(files), root)

    # Colecção limpa (ver docstring).
    client = chromadb.PersistentClient(path=config.DB_PATH)
    try:
        client.delete_collection("code")
    except Exception:
        pass
    collection = client.get_or_create_collection("code")

    records = []   # (id, text, metadata)
    for fp in files:
        for i, c in enumerate(chunking.chunk_file(fp, root=root)):
            records.append((f"{fp}::chunk{i}", c["text"],
                            {"file": fp, "line": c["line"],
                             "symbol": c["symbol"], "language": c["language"]}))
    log.info("%d chunks", len(records))

    errors = 0
    for start in tqdm(range(0, len(records), EMBED_BATCH), desc="Embedding", unit="batch"):
        batch = records[start:start + EMBED_BATCH]
        texts = [r[1] for r in batch]
        try:
            embeddings = retrieval.embed_docs(texts)
            collection.upsert(ids=[r[0] for r in batch], embeddings=embeddings,
                              documents=texts, metadatas=[r[2] for r in batch])
        except Exception as e:
            errors += len(batch)
            log.error("Batch @%d falhou: %s", start, e)

    retrieval.invalidate_bm25()   # corpus mudou; próxima query reconstrói o BM25
    log.info("Concluído — %d chunks, %d erros", len(records) - errors, errors)


if __name__ == "__main__":
    project = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else config.PROJECT_ROOT)
    if not os.path.isdir(project):
        log.error("Directório não existe: %s", project)
        sys.exit(1)

    log.info("Perfil: %s | Embed: %s | DB: %s", config.PROFILE, config.EMBED_MODEL, config.DB_PATH)
    try:
        retrieval.embed_docs(["ping"])       # falha cedo se o Ollama/modelo não estiver pronto
    except Exception as e:
        log.error("Ollama indisponível ou modelo '%s' em falta: %s", config.EMBED_MODEL, e)
        log.error("Corre 'ollama pull %s' e confirma que o Ollama está a correr.", config.EMBED_MODEL)
        sys.exit(1)

    index_project(project)
