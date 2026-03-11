"""
Indexador de codebase para ChromaDB.

Melhorias:
- Upsert (sem duplicados se correr várias vezes)
- Chunking semântico (respeita fronteiras de funções/classes)
- Mais extensões de ficheiros
- Path via CLI arg
- Progress bar (tqdm)
- Error handling robusto
- Logging em vez de print
"""
import os
import re
import sys
import logging
import ollama
import chromadb
from tqdm import tqdm

import config

sys.stdout.reconfigure(encoding="utf-8")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─── ChromaDB ────────────────────────────────────
client = chromadb.PersistentClient(path=config.DB_PATH)
collection = client.get_or_create_collection(name="code")


def get_embedding(text: str) -> list[float]:
    """Gera embedding via Ollama."""
    response = ollama.embeddings(model=config.EMBED_MODEL, prompt=text)
    return response["embedding"]


# ─── Chunking semântico ──────────────────────────

# Padrões que indicam início de bloco lógico em várias linguagens
_BLOCK_PATTERNS = re.compile(
    r"^(?:"
    r"(?:export\s+)?(?:async\s+)?(?:function|class|const|let|var|def|interface|type|enum)\s"
    r"|(?:public|private|protected|static)\s"
    r"|(?:describe|it|test|beforeEach|afterEach)\s*\("
    r"|(?:app|router|server)\.\w+"
    r"|@\w+"                          # decorators
    r"|module\.exports"
    r"|#{1,6}\s"                      # markdown headings
    r")",
    re.MULTILINE,
)


def chunk_file_semantic(
    path: str,
    max_lines: int = config.CHUNK_LINES,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[dict]:
    """
    Chunking que tenta respeitar fronteiras lógicas do código.
    1. Tenta cortar em início de funções/classes.
    2. Se o bloco ficar maior que max_lines, corta por linhas com overlap.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except (OSError, PermissionError) as e:
        log.warning("Não consegui ler %s: %s", path, e)
        return []

    if not lines:
        return []

    # Encontra linhas que são início de bloco
    boundaries = [0]
    for i, line in enumerate(lines):
        if i == 0:
            continue
        if _BLOCK_PATTERNS.match(line.lstrip()):
            boundaries.append(i)
    boundaries.append(len(lines))

    # Agrupa blocos contíguos até max_lines
    raw_chunks = []
    buf_start = boundaries[0]
    for b in boundaries[1:]:
        if (b - buf_start) >= max_lines:
            # O buffer já atingiu o limite — flush
            raw_chunks.append((buf_start, b))
            buf_start = max(b - overlap, buf_start)
        # Se for o último boundary, flush
        if b == len(lines) and buf_start < b:
            raw_chunks.append((buf_start, b))

    # Se não gerou nenhum chunk (ficheiro pequeno), usa tudo
    if not raw_chunks:
        raw_chunks = [(0, len(lines))]

    # Converte para dicts
    chunks = []
    for start, end in raw_chunks:
        text = "".join(lines[start:end])
        if text.strip():
            chunks.append({"text": text, "line": start})

    # Fallback: se chunks ficaram enormes, subdividir com overlap simples
    final = []
    for chunk in chunks:
        chunk_lines = chunk["text"].splitlines(keepends=True)
        if len(chunk_lines) <= max_lines * 2:
            final.append(chunk)
        else:
            i = 0
            base_line = chunk["line"]
            while i < len(chunk_lines):
                sub_text = "".join(chunk_lines[i : i + max_lines])
                if sub_text.strip():
                    final.append({"text": sub_text, "line": base_line + i})
                i += max_lines - overlap

    return final


def collect_files(root: str) -> list[str]:
    """Recolhe todos os ficheiros elegíveis no projecto."""
    files = []
    for dirpath, _, filenames in os.walk(root):
        if any(skip in dirpath for skip in config.SKIP_DIRS):
            continue
        for fname in filenames:
            if any(fname.endswith(ext) for ext in config.EXTENSIONS):
                files.append(os.path.join(dirpath, fname))
    return files


def index_project(root: str) -> None:
    """Indexa o projecto inteiro com upsert (idempotente)."""
    files = collect_files(root)
    if not files:
        log.warning("Nenhum ficheiro encontrado em %s", root)
        return

    log.info("Encontrados %d ficheiros para indexar em %s", len(files), root)

    total_chunks = 0
    errors = 0

    for filepath in tqdm(files, desc="Ficheiros", unit="file"):
        chunks = chunk_file_semantic(filepath)
        for i, chunk in enumerate(chunks):
            chunk_id = f"{filepath}::chunk{i}"
            try:
                embedding = get_embedding(chunk["text"])
                collection.upsert(
                    ids=[chunk_id],
                    embeddings=[embedding],
                    documents=[chunk["text"]],
                    metadatas=[{
                        "file": filepath,
                        "line": chunk["line"],
                    }],
                )
                total_chunks += 1
            except Exception as e:
                errors += 1
                log.error("Erro ao indexar %s: %s", chunk_id, e)

    log.info(
        "Concluído — %d chunks indexados, %d erros, de %d ficheiros em %s",
        total_chunks, errors, len(files), root,
    )


if __name__ == "__main__":
    project = sys.argv[1] if len(sys.argv) > 1 else config.PROJECT_ROOT
    project = os.path.abspath(project)

    if not os.path.isdir(project):
        log.error("Directório não existe: %s", project)
        sys.exit(1)

    log.info("Perfil: %s | Embed: %s", config.PROFILE, config.EMBED_MODEL)
    log.info("A indexar: %s", project)
    log.info("DB: %s", config.DB_PATH)

    try:
        # Testa se o Ollama está acessível
        ollama.embeddings(model=config.EMBED_MODEL, prompt="test")
        log.info("Ollama OK — modelo %s carregado", config.EMBED_MODEL)
    except Exception as e:
        log.error("Ollama não acessível: %s", e)
        log.error("Certifica-te que o Ollama está a correr e que '%s' está instalado.", config.EMBED_MODEL)
        sys.exit(1)

    index_project(project)
