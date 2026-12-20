"""Compare chat models on the same RAG questions: accuracy, response time, RAM, CPU, VRAM.

  py eval.py --models llama3.2:3b phi4-mini:3.8b granite4:3b
  py eval.py --questions questions.csv --out results.json

questions.csv columns: question, expected_answer, key_facts   (key_facts separated by |)
Then build the page with:  py report.py
History is off: every question is asked on its own, temperature 0.
"""
import argparse, csv, io, json, os, platform, re, statistics, subprocess, threading, time

import psutil

import rag

HERE = os.path.dirname(os.path.abspath(__file__))


def vram_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.split()
        return float(out[0])
    except Exception:  # no NVIDIA GPU / nvidia-smi missing
        return None


class Sampler(threading.Thread):
    """Polls the Ollama processes while a question runs: peak RAM, average CPU, peak VRAM."""

    def __init__(self, every=0.5):
        super().__init__(daemon=True)
        self.every, self.stop_flag = every, threading.Event()
        self.procs, self.ram, self.cpu, self.vram = {}, [], [], []

    def run(self):
        n = psutil.cpu_count()
        while not self.stop_flag.is_set():
            total_rss = total_cpu = 0.0
            for p in psutil.process_iter(["name"]):
                # ollama.exe is the server; llama-server.exe is the runner that actually holds the model.
                # ("ollama app.exe", the tray UI, is excluded: it isn't doing inference.)
                if (p.info["name"] or "").lower() not in ("ollama.exe", "llama-server.exe", "ollama", "llama-server"):
                    continue
                p = self.procs.setdefault(p.pid, p)
                try:
                    total_rss += p.memory_info().rss
                    total_cpu += p.cpu_percent(None)  # first call per process returns 0 and primes it
                except psutil.Error:
                    pass
            self.ram.append(total_rss / 2**20)
            self.cpu.append(total_cpu / n)  # share of the whole machine, 0-100
            v = vram_mb()
            if v is not None:
                self.vram.append(v)
            self.stop_flag.wait(self.every)

    def finish(self):
        self.stop_flag.set()
        self.join()
        return {"peak_ram_mb": max(self.ram, default=0), "avg_cpu_pct": statistics.fmean(self.cpu[1:] or self.cpu or [0]),
                "peak_vram_mb": max(self.vram, default=None)}


def load_questions(path):
    raw = open(path, "rb").read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:  # Excel's "CSV" export on Windows is cp1252 (curly quotes become byte 0x92)
        text = raw.decode("cp1252")
    rows = [{k.strip().lower(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(io.StringIO(text, newline=""))]
    for i, r in enumerate(rows, 2):
        if not r.get("question") or not r.get("key_facts"):
            raise SystemExit(f"{path} line {i}: needs both 'question' and 'key_facts'")
        r["facts"] = [f.strip() for f in r["key_facts"].split("|") if f.strip()]
    return rows


def norm(s):  # case, commas in numbers and extra whitespace shouldn't count as a miss
    return " ".join(s.lower().replace(",", "").split())


def found(fact, text):
    """Is `fact` in `text`? A fact starting/ending with a letter must not touch another letter (so "AI" isn't found in
    "explain"); one starting/ending with a digit must not touch another digit. Letters next to digits are fine, which
    matters because PDF extraction glues them together ("29out of 30")."""
    f = norm(fact)
    before = r"(?<![^\W\d_])" if f[0].isalpha() else r"(?<!\d)" if f[0].isdigit() else ""
    after = r"(?![^\W\d_])" if f[-1].isalpha() else r"(?!\d)" if f[-1].isdigit() else ""
    return re.search(before + re.escape(f) + after, norm(text)) is not None


def score(answer, facts):
    hits = [found(f, answer) for f in facts]
    return hits, sum(hits) / len(hits)


def diagnose(facts, answer_hits, retrieved_hits, corpus_hits):
    """Why an answer missed. Judged on the facts the answer lacks:
    check_question = a missing fact isn't in any document (question or key fact is probably mis-framed);
    retrieval = it's in the documents but wasn't among the chunks shown to the model;
    model = it was shown and the model still didn't produce it."""
    missed = [i for i, h in enumerate(answer_hits) if not h]
    if not missed:
        return "correct"
    if any(not corpus_hits[i] for i in missed):
        return "check_question"
    if any(not retrieved_hits[i] for i in missed):
        return "retrieval"
    return "model"


def unload_others():
    """Unload every chat model so each one is measured from a cold start (the embedding model stays)."""
    import urllib.request
    running = json.load(urllib.request.urlopen(rag.OLLAMA + "/api/ps")).get("models", [])
    for m in running:
        if not m["name"].startswith(rag.EMBED_MODEL):
            rag.post("/api/generate", {"model": m["name"], "keep_alive": 0}).close()
    time.sleep(2)


def run_question(model, items, q):
    t0 = time.time()
    messages, hits = rag.build_messages(items, [], q["question"])  # history off
    retrieval_s = time.time() - t0
    body = {"model": model, "stream": True, "keep_alive": rag.KEEP_ALIVE, "messages": messages,
            "options": {"temperature": 0, "seed": 0}}
    sampler = Sampler()
    sampler.start()
    answer, ttft, last = "", None, {}
    t1 = time.time()
    with rag.post("/api/chat", body) as r:
        for line in r:
            if not line.strip():
                continue
            d = json.loads(line)
            piece = d.get("message", {}).get("content", "")
            if piece and ttft is None:
                ttft = time.time() - t1
            answer += piece
            if d.get("done"):
                last = d
    total = time.time() - t1
    res = sampler.finish()
    hits_ok, acc = score(answer, q["facts"])
    retrieved_text = "\n".join(h["text"] for h in hits)
    retrieved_hits = [found(f, retrieved_text) for f in q["facts"]]
    corpus_hits = [any(found(f, c["text"]) for c in items) for f in q["facts"]]
    tps = last["eval_count"] / (last["eval_duration"] / 1e9) if last.get("eval_duration") else None
    return {"question": q["question"], "expected": q.get("expected_answer", ""), "facts": q["facts"], "facts_hit": hits_ok,
            "accuracy": acc, "answer": answer.strip(), "retrieval_s": retrieval_s, "ttft_s": ttft, "total_s": total,
            "tokens_per_s": tps, "sources": sorted({h["source"] for h in hits}), "retrieved_hits": retrieved_hits,
            "corpus_hits": corpus_hits, "diagnosis": diagnose(q["facts"], hits_ok, retrieved_hits, corpus_hits), **res}


def run_model(model, items, questions):
    print(f"\n== {model}")
    unload_others()
    rag.embed(["warmup"])
    t = time.time()  # model load + first (1-token) generation
    rag.post("/api/chat", {"model": model, "stream": False, "keep_alive": rag.KEEP_ALIVE, "options": {"num_predict": 1},
                           "messages": [{"role": "user", "content": "hi"}]}).close()
    load_s = time.time() - t
    out = []
    for i, q in enumerate(questions, 1):
        r = run_question(model, items, q)
        out.append(r)
        print(f"  {i}/{len(questions)}  acc {r['accuracy']:.0%}  ttft {r['ttft_s']:.1f}s  total {r['total_s']:.1f}s  ram {r['peak_ram_mb']:.0f}MB")
    med = lambda k: statistics.median(r[k] for r in out if r[k] is not None)
    tps = [r["tokens_per_s"] for r in out if r["tokens_per_s"]]
    vr = [r["peak_vram_mb"] for r in out if r["peak_vram_mb"] is not None]
    return {"model": model, "load_s": load_s, "questions": out,
            "summary": {"accuracy": statistics.fmean(r["accuracy"] for r in out),
                        "fully_correct": sum(r["accuracy"] == 1 for r in out), "n": len(out),
                        "retrieval_recall": statistics.fmean(sum(r["retrieved_hits"]) / len(r["retrieved_hits"]) for r in out),
                        "diagnosis": {d: sum(r["diagnosis"] == d for r in out) for d in ("correct", "check_question", "retrieval", "model")},
                        "ttft_s": med("ttft_s"), "total_s": med("total_s"),
                        "tokens_per_s": statistics.fmean(tps) if tps else None,
                        "peak_ram_mb": max(r["peak_ram_mb"] for r in out),
                        "avg_cpu_pct": statistics.fmean(r["avg_cpu_pct"] for r in out),
                        "peak_vram_mb": max(vr) if vr else None}}


def hardware():
    gpu = None
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        pass
    return {"cpu": platform.processor(), "cores": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "gpu": gpu, "os": platform.platform()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["llama3.2:3b", "phi4-mini:3.8b", "granite4:3b"])
    ap.add_argument("--questions", default=os.path.join(HERE, "questions.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    a = ap.parse_args()
    questions = load_questions(a.questions)
    with open(rag.INDEX, encoding="utf-8") as fh:
        items = json.load(fh)
    results = {"meta": {"date": time.strftime("%Y-%m-%d %H:%M"), "hardware": hardware(), "embed_model": rag.EMBED_MODEL,
                        "top_k": rag.TOP_K, "chunks": len(items), "questions": len(questions)}, "models": []}
    for m in a.models:
        results["models"].append(run_model(m, items, questions))
        with open(a.out, "w", encoding="utf-8") as fh:  # save after each model so a crash keeps earlier results
            json.dump(results, fh, indent=1)
    print(f"\nSaved {a.out}. Now run: py report.py")


if __name__ == "__main__":
    main()
