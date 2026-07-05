"""Chunking consciente de linguagem.

Corta em fronteiras lógicas (função/classe) e mede o tamanho em caracteres, não
em nº de linhas, para não partir funções a meio. Cada chunk carrega o símbolo
onde vive e, se PREPEND_CONTEXT, um cabeçalho file+símbolo — o que dá ao
embedding/BM25 contexto que o corpo do chunk sozinho não tem (o "cheap
contextual retrieval"). Linhas são 1-based porque servem para citar file:line.

Fronteira ideal seria AST (tree-sitter); padrões por linguagem chegam para o
grosso e mantêm números de linha exactos e o código legível.
"""
import os
import re
import logging

import config

log = logging.getLogger(__name__)

_TS_JS = (
    r"(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+\w+"
    r"|(?:export\s+)?(?:abstract\s+)?class\s+\w+"
    r"|(?:export\s+)?(?:const|let|var)\s+\w+\s*="
    r"|(?:export\s+)?(?:interface|type|enum)\s+\w+"
    r"|(?:public|private|protected|static)\s+\w+"
    r"|(?:describe|it|test|beforeEach|afterEach)\s*\("
    r"|@\w+"
)
_PY = r"(?:async\s+)?def\s+\w+|class\s+\w+|@\w+"
_MD = r"#{1,6}\s"

_BOUNDARY = {
    "ts": re.compile(rf"^\s*(?:{_TS_JS})"),
    "js": re.compile(rf"^\s*(?:{_TS_JS})"),
    "python": re.compile(rf"^\s*(?:{_PY})"),
    "markdown": re.compile(rf"^{_MD}"),
}
_GENERIC_BOUNDARY = re.compile(rf"^\s*(?:{_TS_JS}|{_PY})")

_SYMBOL_NAME = re.compile(
    r"(?:function|class|def|interface|type|enum)\s+(\w+)"
    r"|(?:const|let|var)\s+(\w+)\s*="
    r"|^\s*(?:public|private|protected|static)\s+(?:async\s+)?(\w+)\s*\("
    r"|^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(\w+)\s*(?:=|\()"
)


# A última alternativa de _SYMBOL_NAME é ampla e apanha keywords de controlo;
# filtra-as para o header de contexto não ficar com "if"/"for" como símbolo.
_KEYWORDS = {"if", "for", "while", "switch", "catch", "return", "else",
             "await", "do", "try", "throw", "new"}


def _symbol_name(line: str) -> str | None:
    m = _SYMBOL_NAME.search(line)
    if not m:
        return None
    name = next((g for g in m.groups() if g), None)
    return None if name in _KEYWORDS else name


def _nearest_symbol(lines: list[str], start: int) -> str:
    for i in range(start, -1, -1):
        if _symbol_name(lines[i]):
            return lines[i].strip()[:100]
    return ""


def chunk_file(path: str, root: str | None = None) -> list[dict]:
    """Devolve chunks {text, line(1-based), symbol, language} para um ficheiro."""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except (OSError, PermissionError) as e:
        log.warning("Não consegui ler %s: %s", path, e)
        return []
    if not lines:
        return []

    ext = os.path.splitext(path)[1].lower()
    language = config.LANG_BY_EXT.get(ext, "")
    boundary = _BOUNDARY.get(language, _GENERIC_BOUNDARY)
    rel = os.path.relpath(path, root) if root else os.path.basename(path)
    rel = rel.replace("\\", "/")

    max_chars = config.CHUNK_MAX_CHARS
    overlap = 3

    bounds = [0] + [i for i in range(1, len(lines)) if boundary.match(lines[i])]
    bounds.append(len(lines))
    blocks = [(bounds[k], bounds[k + 1]) for k in range(len(bounds) - 1)]

    # Empacota blocos até ao limite; começa novo chunk com overlap de contexto.
    raw = []
    cur_start, cur_chars = None, 0
    for (s, e) in blocks:
        block_chars = sum(len(lines[i]) for i in range(s, e))
        if cur_start is None:
            cur_start, cur_chars = s, 0
        if cur_chars > 0 and cur_chars + block_chars > max_chars:
            raw.append((cur_start, s))
            cur_start = max(s - overlap, 0)
            cur_chars = sum(len(lines[i]) for i in range(cur_start, s))
        cur_chars += block_chars
        if block_chars > max_chars:      # bloco isolado gigante → corta já
            raw.append((cur_start, e))
            cur_start, cur_chars = None, 0
    if cur_start is not None and cur_start < len(lines):
        raw.append((cur_start, len(lines)))
    if not raw:
        raw = [(0, len(lines))]

    # Rede de segurança: subdivide spans que continuem enormes (ex.: minified).
    spans = []
    for (s, e) in raw:
        if sum(len(lines[i]) for i in range(s, e)) <= max_chars * 2:
            spans.append((s, e))
            continue
        i = s
        while i < e:
            j, c = i, 0
            while j < e and c < max_chars:
                c += len(lines[j]); j += 1
            spans.append((i, j))
            i = max(j - overlap, i + 1)

    chunks = []
    for (s, e) in spans:
        code = "".join(lines[s:e])
        if not code.strip():
            continue
        symbol = _nearest_symbol(lines, s)
        text = code
        if config.PREPEND_CONTEXT:
            header = f"// file: {rel}\n" + (f"// context: {symbol}\n" if symbol else "")
            text = header + code
        chunks.append({"text": text, "line": s + 1, "symbol": symbol,
                       "language": language or ext.lstrip(".")})
    return chunks
