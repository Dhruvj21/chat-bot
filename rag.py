"""Minimal local RAG: python rag.py index | chat
Needs Python 3.8+ (stdlib only; pypdf for PDFs) and a running Ollama with llama3.2:3b + nomic-embed-text."""
import json, os, re, sys, urllib.error, urllib.request

# 127.0.0.1, not localhost: on Windows "localhost" tries IPv6 first and adds ~2s to every request
OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
KEEP_ALIVE = "30m"  # keep models loaded between questions (Ollama default is 5m)
CHAT_MODEL = os.environ.get("CHAT_MODEL", "llama3.2:3b")
EMBED_MODEL = "nomic-embed-text"  # must be the same for indexing and querying
HERE = os.path.dirname(os.path.abspath(__file__))
DOCS, INDEX = os.path.join(HERE, "docs"), os.path.join(HERE, "index.json")
TOP_K = 3  # more chunks = fewer retrieval misses, but ~5s extra first-token time per 1000 tokens on this laptop


def post(path, body):
    req = urllib.request.Request(OLLAMA + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req)


def embed(inputs):
    with post("/api/embed", {"model": EMBED_MODEL, "input": inputs, "keep_alive": KEEP_ALIVE}) as r:
        return json.load(r)["embeddings"]


def chunk(text, size=400, overlap=150):
    """Pack paragraphs into ~size-char chunks; each chunk repeats the last `overlap` chars of the previous one,
    so a fact sitting on a boundary appears whole in at least one chunk."""
    out, cur = [], ""
    paras = [p[i:i + size] for p in re.split(r"\n\s*\n", text) for i in range(0, max(len(p), 1), size)]  # hard-cut oversized paragraphs
    for para in paras:
        if cur and len(cur) + len(para) > size:
            out.append(cur.strip())
            cur = cur.strip()[-overlap:] + "\n\n"
        cur += para + "\n\n"
    if cur.strip() and (not out or len(cur.strip()) > overlap + 1):  # skip a tail that is only overlap
        out.append(cur.strip())
    return out


def sections(path):
    """Split a file along its natural sections so chunks never straddle them: PDF pages, markdown headings."""
    if path.lower().endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError:
            sys.exit("PDF support needs: py -m pip install pypdf cryptography")
        # shortcut: no OCR, so scanned/image-only PDFs yield no text; upgrade if you need them
        return [p.extract_text() or "" for p in PdfReader(path).pages]
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    return re.split(r"\n(?=#{1,6} )", text) if path.lower().endswith(".md") else [text]


# nomic-embed-text is trained with these task prefixes; using them improves retrieval
def doc_text(source, text):
    return f"search_document: {os.path.splitext(source)[0].replace('_', ' ')}\n{text}"  # file name helps "TOEFL" find the TOEFL report


def query_text(q):
    return "search_query: " + q


def dot(a, b):  # /api/embed returns unit vectors, so dot product = cosine similarity
    return sum(x * y for x, y in zip(a, b))


def build_index():
    items = []
    for f in sorted(os.listdir(DOCS)):
        if f.lower().endswith((".md", ".txt", ".pdf")):
            try:
                secs = sections(os.path.join(DOCS, f))
            except Exception as e:  # one bad PDF (e.g. password-protected) shouldn't stop the rest
                print(f"Skipping {f}: {type(e).__name__}")
                continue
            if not any(s.strip() for s in secs):
                print(f"Skipping {f}: no extractable text")
                continue
            items += [{"source": f, "text": t} for s in secs if s.strip() for t in chunk(s)]
    if not items:
        sys.exit("No readable .md/.txt/.pdf files in docs/")
    for it, vec in zip(items, embed([doc_text(i["source"], i["text"]) for i in items])):
        it["vec"] = vec
    with open(INDEX, "w", encoding="utf-8") as fh:
        json.dump(items, fh)
    print(f"Indexed {len(items)} chunks from {DOCS}")


MAX_TURNS = 3  # past question/answer pairs sent back; more history = slower first token


def build_messages(items, history, question):
    """Retrieve chunks and build the chat messages. Shared with eval.py so both use the identical prompt."""
    # a follow-up like "and outside the context?" embeds poorly alone, so search with the previous question too
    prev = history[-2]["content"] + " " if history else ""
    qv = embed([query_text(prev + question)])[0]
    hits = sorted(items, key=lambda it: dot(qv, it["vec"]), reverse=True)[:TOP_K]
    context = "\n\n---\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    system = ("You are a helpful assistant. Excerpts from the user's documents are below; use them when they are relevant. "
              "If they don't contain the answer, answer from your own general knowledge and say briefly that it wasn't "
              "in the documents. Don't claim the user's documents say things they don't.\n\nDocuments:\n" + context)
    messages = [{"role": "system", "content": system}] + history[-2 * MAX_TURNS:] + [{"role": "user", "content": question}]
    return messages, hits


def ask(items, history, question):
    messages, hits = build_messages(items, history, question)
    body = {"model": CHAT_MODEL, "stream": True, "keep_alive": KEEP_ALIVE, "messages": messages}
    answer = ""
    with post("/api/chat", body) as r:
        for line in r:  # newline-delimited JSON
            if line.strip():
                piece = json.loads(line).get("message", {}).get("content", "")
                answer += piece
                print(piece, end="", flush=True)
    history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    print(f"\n(searched: {', '.join(dict.fromkeys(h['source'] for h in hits))})\n")


def chat():
    if not os.path.exists(INDEX):
        sys.exit("Run `python rag.py index` first")
    with open(INDEX, encoding="utf-8") as fh:
        items = json.load(fh)
    print("Loading models...")  # pay the cold-start cost now, not on the first question
    embed(["warmup"])
    # a real 1-token generation: an empty request returns before the model is fully ready
    post("/api/chat", {"model": CHAT_MODEL, "stream": False, "keep_alive": KEEP_ALIVE, "options": {"num_predict": 1},
                       "messages": [{"role": "user", "content": "hi"}]}).close()
    print("Ask about your docs (Ctrl+C to quit)")
    history = []
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q:
            ask(items, history, q)


if __name__ == "__main__":
    cmd = {"index": build_index, "chat": chat}.get(sys.argv[1] if len(sys.argv) > 1 else "")
    if not cmd:
        sys.exit("usage: python rag.py index | chat")
    try:
        cmd()
    except urllib.error.URLError:
        sys.exit("Can't reach Ollama. Is it running?")
