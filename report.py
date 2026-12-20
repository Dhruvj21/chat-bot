"""Turn results.json (from eval.py) into a self-contained report.html.   py report.py"""
import html, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results.json")
OUT = os.path.join(HERE, "report.html")

# (summary key, label, unit formatter, higher_is_better)
COLS = [
    ("accuracy", "Accuracy", lambda v: f"{v:.0%}", True),
    ("ttft_s", "Time to first token", lambda v: f"{v:.2f} s", False),
    ("total_s", "Response time", lambda v: f"{v:.2f} s", False),
    ("tokens_per_s", "Speed", lambda v: f"{v:.1f} tok/s", True),
    ("peak_ram_mb", "RAM (peak)", lambda v: f"{v / 1024:.2f} GB", False),
    ("peak_vram_mb", "VRAM (peak)", lambda v: f"{v / 1024:.2f} GB", False),
    ("avg_cpu_pct", "CPU (avg)", lambda v: f"{v:.0f}%", False),
]

CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#14171c;--mute:#5d6674;--line:#e3e6eb;--accent:#2f5fd0;--good:#117a45;--goodbg:#e2f5ea;--bad:#b3261e;--badbg:#fbe9e7;--mid:#8a5a00;--midbg:#fdf1d9}
@media(prefers-color-scheme:dark){:root{--bg:#0f1216;--card:#171b21;--ink:#e8ebf0;--mute:#9aa4b2;--line:#272d36;--accent:#7ea2ff;--good:#5bd490;--goodbg:#12301f;--bad:#ff8a80;--badbg:#3a1815;--mid:#f0b94d;--midbg:#352a10}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:26px;margin:0 0 4px;letter-spacing:-.01em}h2{font-size:17px;margin:36px 0 12px}
.sub{color:var(--mute);margin:0 0 24px}
.meta{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 8px}
.chip{background:var(--card);border:1px solid var(--line);border-radius:999px;padding:4px 12px;font-size:13px;color:var(--mute)}
.chip b{color:var(--ink);font-weight:600}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:12px 16px;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
thead th{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--mute);font-weight:600;border-bottom:1px solid var(--line)}
tbody tr+tr td{border-top:1px solid var(--line)}
td.model{font-weight:600}
.best{color:var(--good);font-weight:700}
.best::before{content:"\\2605\\00a0";font-size:11px}
.bar{display:inline-block;width:70px;height:6px;border-radius:3px;background:var(--line);vertical-align:middle;margin-right:8px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--accent)}
.note{color:var(--mute);font-size:13px;margin:10px 2px 0}
.q{white-space:normal;min-width:220px;max-width:340px;text-align:left}
.pill{display:inline-block;border-radius:999px;padding:2px 10px;font-size:12px;font-weight:600}
.info{background:color-mix(in srgb,var(--accent) 16%,transparent);color:var(--accent)}
.ok{background:var(--goodbg);color:var(--good)}.part{background:var(--midbg);color:var(--mid)}.no{background:var(--badbg);color:var(--bad)}
td.cell{text-align:left;white-space:normal;min-width:170px;vertical-align:top}
.t{color:var(--mute);font-size:12px;margin-left:6px}
details{margin-top:6px}summary{cursor:pointer;color:var(--accent);font-size:13px}
.ans{margin:6px 0 0;padding:8px 10px;background:var(--bg);border-radius:8px;font-size:13px;white-space:pre-wrap;max-width:320px}
.facts{margin-top:6px;font-size:12px;color:var(--mute)}.facts s{color:var(--bad)}.facts u{color:var(--good);text-decoration:none}
"""


def best_index(values, higher):
    ok = [(v, i) for i, v in enumerate(values) if v is not None]
    return (max if higher else min)(ok)[1] if len(ok) > 1 else None


def pill(acc):
    cls, label = ("ok", "Correct") if acc == 1 else ("no", "Missed") if acc == 0 else ("part", f"{acc:.0%}")
    return f'<span class="pill {cls}">{label}</span>'


DIAG = {  # key -> (label, pill class, meaning)
    "correct": ("Correct", "ok", "Every key fact was in the answer."),
    "check_question": ("Check question", "part", "A missing fact isn't in any document, so the question or key fact is probably mis-framed."),
    "retrieval": ("Retrieval miss", "info", "The fact is in the documents but the search didn't hand that chunk to the model."),
    "model": ("Model error", "no", "The chunk with the fact was shown to the model and it still got it wrong."),
}


def diagnosis_table(models):
    head = "".join(f'<th title="{html.escape(v[2])}">{v[0]}</th>' for v in DIAG.values())
    rows = []
    for m in models:
        d, n = m["summary"]["diagnosis"], m["summary"]["n"]
        cells = "".join(f"<td>{d[k]}<span class='t'>/ {n}</span></td>" for k in DIAG)
        rows.append(f'<tr><td class="model">{html.escape(m["model"])}</td>{cells}</tr>')
    legend = " ".join(f'<span class="pill {v[1]}">{v[0]}</span> {html.escape(v[2])}<br>' for k, v in DIAG.items() if k != "correct")
    return (f'<div class="card"><table><thead><tr><th>Model</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
            f'<p class="note">{legend}</p>')


def summary_table(models):
    head = "".join(f"<th>{c[1]}</th>" for c in COLS) + "<th>Load time</th>"
    best = {k: best_index([m["summary"].get(k) for m in models], hi) for k, _, _, hi in COLS}
    rows = []
    for i, m in enumerate(models):
        s, cells = m["summary"], []
        for k, _, fmt, _ in COLS:
            v = s.get(k)
            if v is None:
                cells.append('<td>n/a</td>')
                continue
            cls = ' class="best"' if best[k] == i else ""
            extra = f'<span class="bar"><i style="width:{v * 100:.0f}%"></i></span>' if k == "accuracy" else ""
            cells.append(f"<td{cls}>{extra}{fmt(v)}</td>")
        sub = f'<span class="t">{s["fully_correct"]}/{s["n"]} fully correct</span>'
        rows.append(f'<tr><td class="model">{html.escape(m["model"])}{sub}</td>{"".join(cells)}<td>{m["load_s"]:.1f} s</td></tr>')
    return f'<div class="card"><table><thead><tr><th>Model</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def question_table(models):
    head = "".join(f"<th style='text-align:left'>{html.escape(m['model'])}</th>" for m in models)
    rows = []
    for qi, q in enumerate(models[0]["questions"]):
        cells = []
        for m in models:
            r = m["questions"][qi]
            facts = " ".join(f"<u>{html.escape(f)}</u>" if h else f"<s>{html.escape(f)}</s>" for f, h in zip(r["facts"], r["facts_hit"]))
            dg = DIAG.get(r.get("diagnosis", ""), None)
            tag = f' <span class="pill {dg[1]}">{dg[0]}</span>' if dg and r["diagnosis"] != "correct" else ""
            cells.append(f'<td class="cell">{pill(r["accuracy"])}{tag}<span class="t">{r["ttft_s"]:.1f}s first token &middot; {r["total_s"]:.1f}s total</span>'
                         f'<div class="facts">{facts}</div><details><summary>Answer</summary><div class="ans">{html.escape(r["answer"])}</div></details></td>')
        exp = f'<div class="facts">Expected: {html.escape(q["expected"])}</div>' if q["expected"] else ""
        rh, ch = q.get("retrieved_hits", []), q.get("corpus_hits", [])  # search is the same for every model
        if rh:
            state = ("all key facts retrieved", "ok") if all(rh) else ("no key fact retrieved", "no") if not any(rh) else (f"{sum(rh)} of {len(rh)} key facts retrieved", "part")
            miss = f'<div class="facts"><span class="pill {state[1]}">{state[0]}</span> from {html.escape(", ".join(q["sources"]))}</div>'
            if not all(ch):
                miss += '<div class="facts">Not in any document: ' + html.escape(", ".join(f for f, c in zip(q["facts"], ch) if not c)) + "</div>"
            exp += miss
        rows.append(f'<tr><td class="q">{qi + 1}. {html.escape(q["question"])}{exp}</td>{"".join(cells)}</tr>')
    return f'<div class="card"><table><thead><tr><th>Question</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def main():
    with open(SRC, encoding="utf-8") as fh:
        data = json.load(fh)
    meta, models = data["meta"], data["models"]
    hw = meta["hardware"]
    chips = [("Run", meta["date"]), ("Questions", meta["questions"]), ("Chunks", meta["chunks"]), ("Top-k", meta["top_k"]),
             ("Embeddings", meta["embed_model"]), ("CPU", f'{hw["cores"]} threads'), ("RAM", f'{hw["ram_gb"]} GB')]
    if hw.get("gpu"):
        chips.append(("GPU", hw["gpu"].replace(", ", " &middot; ")))
    chip_html = "".join(f'<span class="chip">{k}: <b>{v if k == "GPU" else html.escape(str(v))}</b></span>' for k, v in chips)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RAG model comparison</title><style>{CSS}</style></head><body><main>
<h1>RAG model comparison</h1><p class="sub">Same documents, same questions, same prompt. Only the chat model changes.</p>
<div class="meta">{chip_html}</div>
<h2>Summary</h2>{summary_table(models)}
<p class="note">&#9733; marks the best value in each column. Times are medians across questions; RAM and VRAM are peaks; CPU is the average share of the whole machine used by Ollama. RAM includes the small embedding model, which is the same for every run. Accuracy is the share of expected key facts found in each answer.</p>
<h2>Why answers missed</h2>{diagnosis_table(models)}
<h2>Per question</h2>{question_table(models)}
<p class="note">Each question is asked on its own with no chat history, temperature 0. Struck-through facts were missing from the answer; click Answer to read it.</p>
</main></body></html>"""
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(page)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
