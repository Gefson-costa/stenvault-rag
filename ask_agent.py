"""RAG agêntico: o modelo decide o que procurar e itera (search → read → grep).

Para código, seguir imports e ler o ficheiro inteiro à volta de um match bate
muitas vezes o retrieve-uma-vez. Requer um modelo com tool-calling (qwen3*);
o deepseek-r1 não serve. As ferramentas estão confinadas a PROJECT_ROOT.
"""
import os
import re
import sys
import json
import logging

import ollama

import config
import retrieval

sys.stdout.reconfigure(encoding="utf-8")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

ROOT = os.path.abspath(config.PROJECT_ROOT)
MAX_STEPS = 6
GREP_MAX_HITS = 40
READ_MAX_LINES = 200


def _safe_path(path: str) -> str | None:
    """Resolve `path` (relativo a ROOT ou absoluto) e recusa fugas de ROOT."""
    p = path if os.path.isabs(path) else os.path.join(ROOT, path)
    p = os.path.abspath(p)
    try:
        if os.path.commonpath([p, ROOT]) != ROOT:
            return None
    except ValueError:      # p e ROOT em drives diferentes (Windows)
        return None
    return p


def _rel(p: str) -> str:
    return os.path.relpath(p, ROOT).replace("\\", "/")


# ─── Ferramentas ─────────────────────────────────
def tool_search_code(query: str) -> str:
    chunks = retrieval.hybrid_retrieve(query)
    if not chunks:
        return "Sem resultados."
    lines = []
    for c in chunks:
        snippet = c["text"].strip().replace("\n", " ")[:160]
        lines.append(f"{_rel(c['file'])}:{c['line']}  {c.get('symbol','')[:50]}  | {snippet}")
    return "\n".join(lines)


def tool_read_file(path: str, start: int = 1, end: int | None = None) -> str:
    p = _safe_path(path)
    if not p or not os.path.isfile(p):
        return f"Ficheiro não encontrado: {path}"
    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    start = max(1, int(start))
    end = min(len(lines), int(end) if end else start + READ_MAX_LINES - 1)
    end = min(end, start + READ_MAX_LINES - 1)      # limita a janela devolvida
    body = "".join(f"{i}: {lines[i-1]}" for i in range(start, end + 1))
    return f"// {_rel(p)} (linhas {start}-{end})\n{body}"


def tool_grep_code(pattern: str) -> str:
    try:
        rx = re.compile(pattern, re.IGNORECASE)
    except re.error as e:
        return f"Regex inválida: {e}"
    hits = []
    for dirpath, _, files in os.walk(ROOT):
        if any(skip in dirpath for skip in config.SKIP_DIRS):
            continue
        for fn in files:
            if not any(fn.endswith(ext) for ext in config.EXTENSIONS):
                continue
            fp = os.path.join(dirpath, fn)
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    for i, line in enumerate(f, 1):
                        if rx.search(line):
                            hits.append(f"{_rel(fp)}:{i}: {line.strip()[:160]}")
                            if len(hits) >= GREP_MAX_HITS:
                                return "\n".join(hits) + f"\n... (limite {GREP_MAX_HITS})"
            except OSError:
                continue
    return "\n".join(hits) if hits else "Sem matches."


_DISPATCH = {"search_code": tool_search_code, "read_file": tool_read_file,
             "grep_code": tool_grep_code}

TOOLS = [
    {"type": "function", "function": {
        "name": "search_code",
        "description": "Busca híbrida (semântica+lexical) na codebase. Devolve file:line + excerto.",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Lê um intervalo de linhas de um ficheiro (para ver o contexto à volta de um match).",
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string"},
                                      "start": {"type": "integer"},
                                      "end": {"type": "integer"}},
                       "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "grep_code",
        "description": "Procura uma regex literal na codebase. Melhor que search_code para nomes exactos de símbolos.",
        "parameters": {"type": "object",
                       "properties": {"pattern": {"type": "string"}},
                       "required": ["pattern"]}}},
]

SYSTEM = (
    "És um assistente que responde a perguntas sobre uma codebase. Usa as "
    "ferramentas para encontrar código exacto antes de responder: search_code "
    "para 'onde é tratado X', grep_code para nomes exactos, read_file para ver "
    "o contexto à volta. Responde em português e cita sempre file:line. "
    "Quando tiveres provas suficientes, responde sem chamar mais ferramentas."
)


def _args(tc) -> dict:
    a = tc["function"]["arguments"]
    return a if isinstance(a, dict) else json.loads(a)


def run_agent(question: str, max_steps: int = MAX_STEPS) -> str:
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": question}]

    for step in range(max_steps):
        retrieval.before_llm()
        # Sem tools no último passo → força uma resposta final.
        use_tools = step < max_steps - 1
        resp = ollama.chat(model=config.AGENT_MODEL, messages=messages,
                           tools=TOOLS if use_tools else None)
        msg = resp["message"]
        calls = msg.get("tool_calls") or []
        messages.append({"role": "assistant",
                         "content": msg.get("content", "") or "",
                         "tool_calls": calls})
        if not calls:
            return retrieval.strip_think(msg.get("content", ""))

        for tc in calls:
            name = tc["function"]["name"]
            try:
                out = _DISPATCH[name](**_args(tc))
            except Exception as e:
                out = f"Erro na ferramenta {name}: {e}"
            log.info("  → %s(%s)", name, _args(tc))
            messages.append({"role": "tool", "tool_name": name, "content": out[:4000]})

    return retrieval.strip_think(messages[-1].get("content", "") or "(sem resposta)")


if __name__ == "__main__":
    log.info("Agente | modelo: %s | root: %s", config.AGENT_MODEL, ROOT)
    if len(sys.argv) > 1:
        print(run_agent(" ".join(sys.argv[1:])))
        sys.exit(0)
    print("Agente RAG interactivo ('sair' para sair)")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("sair", "exit", "quit", "q"):
            break
        print("\n" + run_agent(q))
