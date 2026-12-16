import os
import argparse, json, re, sys, urllib.request
from pathlib import Path
import numpy as np
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
INDEX_DIR = Path("index")
EMB_MODEL = os.getenv("EMB_MODEL", "intfloat/multilingual-e5-small")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b-instruct")


def load_docs(folder):
    docs = {}
    for p in sorted(Path(folder).rglob("*")):
        if p.suffix.lower() in {".md", ".txt"}:
            docs[p.name] = p.read_text(encoding="utf-8")
    if not docs:
        sys.exit(f"В {folder} нет .md/.txt файлов")
    return docs

def split_long(text, max_chars):
    parts = []
    for p in (p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()):
        if len(p) <= max_chars:
            parts.append(p); continue
        cur = ""
        for s in re.split(r"(?<=[.!?])\s+", p):
            if cur and len(cur) + len(s) > max_chars:
                parts.append(cur); cur = ""
            cur += (" " if cur else "") + s
        if cur: parts.append(cur)
    chunks, cur = [], []
    for p in parts:
        if cur and sum(map(len, cur)) + len(p) > max_chars:
            chunks.append("\n".join(cur)); cur = [cur[-1]]
        cur.append(p)
    if cur: chunks.append("\n".join(cur))
    return chunks

def chunk_text(text, max_chars=600):
    title, head, buf, sections = "", "", [], []
    def flush():
        body = "\n".join(buf).strip()
        if body: sections.append((title, head, body))
    for line in text.splitlines():
        m = re.match(r"(#{1,6})\s+(.*)", line)
        if m:
            flush(); buf = []
            if len(m[1]) == 1: title, head = m[2], ""
            else: head = m[2]
        else:
            buf.append(line)
    flush()
    out = []
    for t, h, body in sections:
        label = " / ".join(x for x in (t, h) if x)
        for piece in split_long(body, max_chars):
            out.append(f"{label}\n{piece}" if label else piece)
    return out

class Dense:
    def __init__(self, emb):
        self.emb = emb; self._model = None
    @staticmethod
    def model():
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(EMB_MODEL)
    @staticmethod
    def encode(model, texts, prefix):
        return model.encode([prefix + t for t in texts], normalize_embeddings=True, show_progress_bar=False)
    def search(self, q, k, min_score=0.0):
        if self._model is None: self._model = self.model()
        qv = self.encode(self._model, [q], "query: ")[0]
        sims = self.emb @ qv
        order = np.argsort(sims)[::-1][:k]
        return [(int(i), float(sims[i])) for i in order if sims[i] >= min_score]

def cmd_ingest(a):
    chunks = []
    for name, text in load_docs(a.folder).items():
        for i, c in enumerate(chunk_text(text)):
            chunks.append({"id": len(chunks), "source": name, "part": i + 1, "text": c})
    INDEX_DIR.mkdir(exist_ok=True)
    (INDEX_DIR / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    np.save(INDEX_DIR / "emb.npy", Dense.encode(Dense.model(), [c["text"] for c in chunks], "passage: "))
    print(f"Проиндексировано: {len(chunks)} чанков из {len({c['source'] for c in chunks})} файлов (dense)")

def load_index():
    if not (INDEX_DIR / "emb.npy").exists():
        sys.exit("Индекс не найден. Сначала: python rag_dense.py ingest docs")
    chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
    return chunks, Dense(np.load(INDEX_DIR / "emb.npy"))

SYSTEM = (
    "Ты помощник по внутренним документам компании. Отвечай на вопрос, используя фрагменты. "
    "Пиши ответ полным предложением и в конце ставь ссылку на фрагмент [номер]. "
    "Сохраняй условия и ограничения из текста (кто, когда, по какой заявке). "
    "Если во фрагменте есть информация по теме вопроса, обязательно перескажи её и сошлись на неё, "
    "даже если вопрос сформулирован другими словами. "
    "Отвечай «В документах нет ответа на этот вопрос.» только если ни один фрагмент "
    "не относится к теме вопроса.\n\n"
    "Пример 1.\n"
    "Фрагменты: [1] О потере пропуска нужно сообщить в охрану в течение 2 часов.\n"
    "Вопрос: Что делать, если потерял пропуск?\n"
    "Ответ: О потере пропуска нужно сообщить в охрану в течение 2 часов [1].\n\n"
    "Пример 2.\n"
    "Фрагменты: [1] Отпуск составляет 28 календарных дней.\n"
    "Вопрос: Сколько стоит обед в столовой?\n"
    "Ответ: В документах нет ответа на этот вопрос."
)

def build_prompt(question, hits):
    ctx = "\n\n".join(f"[{n}] (файл: {c['source']})\n{c['text']}" for n, (c, _) in enumerate(hits, 1))
    return f"Фрагменты документов:\n\n{ctx}\n\nВопрос: {question}\nОтвет:"

def call_llm(prompt):
    body = json.dumps({"model": LLM_MODEL, "stream": False, "options": {"temperature": 0.1},
                       "messages": [{"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)["message"]["content"].strip()
    except Exception as e:
        sys.exit(f"Не удалось обратиться к Ollama ({OLLAMA_URL}): {e}")

def is_refusal(text):
    return text.lower().lstrip().startswith("в документах нет ответа") and len(text) < 120

def answer(question, chunks, retriever, k=3, min_score=0.0, use_llm=True):
    hits = [(chunks[i], s) for i, s in retriever.search(question, k, min_score)]
    print(f"\nВопрос: {question}\n")
    if not hits:
        print("Ничего релевантного не найдено.\n"); return
    if not use_llm:
        for n, (c, s) in enumerate(hits, 1):
            print(f"[{n}] score={s:.3f} {c['source']} #{c['part']}\n{c['text']}\n")
        return

    print("Генерация", flush=True)
    text = call_llm(build_prompt(question, hits))
    # dense всегда возвращает k результатов, из-за шума малая модель может отказаться
    if is_refusal(text) and len(hits) > 1:
        retry = call_llm(build_prompt(question, hits[:1]))
        if not is_refusal(retry):
            text, hits = retry, hits[:1]

    if is_refusal(text):
        print("Ответ: В документах нет ответа на этот вопрос.\n")
        print("Ближайшие найденные фрагменты:")
        for c, s in hits:
            print(f"  - {c['source']} (score={s:.2f}): {c['text'].replace(chr(10), ' ')[:120]}…")
        print()
        return

    print("Ответ:", text, "\n")
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(hits)})
    if not cited:
        print("Модель не указала источники!")
        cited = list(range(1, len(hits) + 1))
    print("Источники:")
    for n in cited:
        c, s = hits[n - 1]
        print(f"  [{n}] {c['source']} (фрагмент {c['part']}, score={s:.2f}): {c['text'].replace(chr(10), ' ')[:160]}…")
    print()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest"); p.add_argument("folder")
    for name in ("ask", "chat"):
        p = sub.add_parser(name)
        p.add_argument("-k", type=int, default=3, help="сколько фрагментов брать")
        p.add_argument("--min-score", type=float, default=0.0, help="отбрасывать фрагменты с близостью ниже порога")
        p.add_argument("--no-llm", action="store_true", help="только поиск, без генерации")
        if name == "ask": p.add_argument("question")
    a = ap.parse_args()
    if a.cmd == "ingest": return cmd_ingest(a)
    chunks, r = load_index()
    if a.cmd == "ask": return answer(a.question, chunks, r, a.k, a.min_score, not a.no_llm)
    print("Введите вопрос (пустая строка — выход)")
    while (q := input("> ").strip()):
        answer(q, chunks, r, a.k, a.min_score, not a.no_llm)

if __name__ == "__main__":
    main()