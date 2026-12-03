import atexit
import json
import os
import re
import requests
import database
import math
import segmentation as segmentation_service
from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from utils import DB_PATH, EMBEDDING, LLM_JUDGE, LLM_CHAT, OLLAMA_URL, get_int, get_float
from service import run_kb_analysis

os.environ.setdefault("MPLBACKEND", "AGG")
app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.environ.get("KB_OUTPUT_DIR", BASE_DIR.parent / "output"))
MODES = ("fixed", "recursive", "semantic")
EMBEDDING_CHOICES = list(
    dict.fromkeys([EMBEDDING,
        "sentence-transformers/all-mpnet-base-v2",
        "mik3ml/multilingual-e5-large-ita",
        "LiquidAI/LFM2.5-Embedding-350M"
    ])
)
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kb_analysis")
atexit.register(executor.shutdown, wait=False)

# Evito la doppia esecuzione nel processo padre del reloader Werkzeug
if os.environ.get("WERKZEUG_RUN_MAIN") == "true" or not app.debug:
    database.init_db(DB_PATH)
    database.mark_interrupted(DB_PATH)

segmentation_service.register_segmentation(app, DB_PATH, OUTPUT_DIR, executor)

'''
    Route
'''
@app.get("/")
def index():
    return render_template("index.html")

@app.get("/dimension")
def dimension():
    return render_template("dimension.html")

@app.get("/help")
def help():
    return render_template("help.html")

@app.get("/contents")
def contents():
    return render_template("contents.html", modes=available_modes(), all_modes=MODES, embeddings=EMBEDDING_CHOICES, llm_judge=LLM_JUDGE)

@app.route("/segmentation", methods=["GET"])
def segmentation_page():
    return render_template("segmentation.html", modes=available_modes(), all_modes=MODES, llm_judge=LLM_JUDGE)

'''
    Gruppo contents
'''
def available_modes():
    return [mode for mode in MODES if (OUTPUT_DIR / f"chunks_{mode}.jsonl").is_file()]

def parse_topics(text):
    topics = {}
    for line in (text or "").splitlines():
        if ":" not in line:
            continue
        area, rest = line.split(":", 1)
        items = [t.strip() for t in rest.split(";") if t.strip()]
        if area.strip() and items:
            topics.setdefault(area.strip()[:60], []).extend(i[:120] for i in items)
    return topics or None

def clamp(value, low, high):
    return max(low, min(high, value))

def parse_run_form(form):
    mode = form.get("mode")
    if mode not in available_modes():
        return None, None, "Sorgente chunk non valida o file non trovato in /output."

    embedding = form.get("embedding", EMBEDDING)
    if embedding not in EMBEDDING_CHOICES:
        return None, None, "Modello di embedding non ammesso."

    use_judge = form.get("use_judge") == "on"
    kwargs = {
        "kb_name": (form.get("kb_name") or "demo").strip()[:60] or "demo",
        "embedding_model": embedding,
        "num_clusters": clamp(get_int(form, "k", 0), 0, 50),
        "min_chunk_chars": clamp(get_int(form, "min_chars", 40), 0, 500),
        "topic_threshold": clamp(get_float(form, "topic_threshold", 0.55), 0.0, 1.0),
        "expected_topics": parse_topics(form.get("topics")),
        "redundancy_threshold": clamp(get_float(form, "threshold", 0.92), 0.70, 1.0),  # sotto 0.70 le coppie esplodono
        "candidate_threshold": clamp(get_float(form, "cand_threshold", 0.85), 0.70, 1.0),
        "numeric_guard": form.get("numeric_guard") == "on",
        "llm_judge": (form.get("judge_model") or LLM_JUDGE).strip()[:80] if use_judge else None,
        "max_judge_pairs": clamp(get_int(form, "max_pairs", 100), 1, 1000)
    }
    return mode, kwargs, None

def _run_analysis_job(run_id, chunks_path, kwargs):
    try:
        run_kb_analysis(chunks_path, run_id=run_id, db_path=DB_PATH, output_dir=str(OUTPUT_DIR), **kwargs)
    except Exception:
        app.logger.exception("Analisi %s fallita", run_id)

@app.get("/api/search")
def api_search():
    query = (request.args.get("q") or "").strip()[:120]
    raw_terms = list(dict.fromkeys(re.findall(r"\w+", query.casefold())))
    terms = [t for t in raw_terms if len(t) >= 2] or raw_terms
    if len(query) < 2 or not terms:
        return jsonify(query=query, results=[])

    folded_query = query.casefold()
    matches = {}
    for mode in MODES:
        path = OUTPUT_DIR / f"chunks_{mode}.jsonl"
        if not path.is_file():
            continue
        try:
            with path.open(encoding="utf-8-sig") as source:
                for line in source:
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError: continue
                    if not isinstance(chunk, dict): 
                        continue
                    text = chunk.get("text")
                    
                    doc_id = chunk.get("doc_id")
                    if not isinstance(text, str) or not isinstance(doc_id, str): 
                        continue
                    
                    folded = text.casefold()
                    if not all(term in folded for term in terms): 
                        continue

                    key = (doc_id, text)
                    match = matches.get(key)
                    if match is None:
                        first_pos = min((folded.find(term) for term in terms if term in folded), default=0)
                        start = max(0, first_pos - 90)
                        end = min(len(text), start + 280)
                        excerpt = text[start:end].strip()
                        if start:
                            excerpt = "…" + excerpt
                        if end < len(text):
                            excerpt += "…"
                        match = {
                            "doc_id": doc_id,
                            "chunk_id": chunk.get("chunk_id", ""),
                            "pages": chunk.get("pages", []),
                            "excerpt": excerpt,
                            "score": sum(folded.count(term) for term in terms) + (10 if folded_query in folded else 0),
                            "modes": []
                        }
                        matches[key] = match
                    if mode not in match["modes"]:
                        match["modes"].append(mode)
        except OSError:
            app.logger.exception(f"Impossibile leggere i chunk per la ricerca: {path}")

    results = sorted(matches.values(), key=lambda item: (-item["score"], item["doc_id"].casefold()))[:15]
    return jsonify(query=query, results=results)

@app.post("/api/contents/run")
def api_run():
    mode, kwargs, error = parse_run_form(request.form)
    if error:
        return jsonify(error=error), 400

    chunks_path = str(OUTPUT_DIR / f"chunks_{mode}.jsonl")
    run_id = database.create_run(DB_PATH, kwargs["kb_name"], chunks_path, {**kwargs, "mode": mode})
    database.set_stage(DB_PATH, run_id, "in coda")
    executor.submit(_run_analysis_job, run_id, chunks_path, kwargs)
    return jsonify(run_id=run_id), 202

def _no_store(response):
    response.headers["Cache-Control"] = "no-store"
    return response

@app.get("/api/contents/runs")
def api_runs():
    return _no_store(jsonify(database.list_runs(DB_PATH, limit=15)))

@app.get("/api/quality-trend")
def api_quality_trend():
    kb_rows, runs = database.quality_trend_runs(DB_PATH)
    kb_names = [row["kb_name"] for row in kb_rows]
    points = []
    excluded_by_kb = {}
    for run in runs:
        coverage = run["cp_kb"]
        redundancy = run["redundancy_r"]
        coherence = run["coherence"]
        if coverage is None or redundancy is None or coherence is None:
            excluded_by_kb[run["kb_name"]] = excluded_by_kb.get(run["kb_name"], 0) + 1
            continue
        
        metrics = {
            "coverage": float(coverage) * 100,
            "redundancyQuality": (1 - float(redundancy)) * 100,
            "coherence": float(coherence) * 100
        }
        product_score = math.prod(v / 100 for v in metrics.values()) * 100
        
        points.append({
            "id": run["id"], "kb_name": run["kb_name"], "created_at": run["created_at"], 
            "metrics": metrics, "score": product_score
        })
    return _no_store(
        jsonify(kb_names=kb_names, default_kb=points[-1]["kb_name"] if points else (kb_names[0] if kb_names else None), runs=points, excluded_by_kb=excluded_by_kb)
    )

@app.get("/api/contents/runs/<int:run_id>")
def api_run_detail(run_id):
    run = database.get_run(DB_PATH, run_id, with_plot=True)
    if run is None:
        return jsonify(error="Run non trovata"), 404
    return _no_store(jsonify(run))

@app.delete("/api/contents/runs/<int:run_id>")
def api_delete_run(run_id):
    outcome = database.delete_run(DB_PATH, run_id)
    if outcome == "not_found":
        return jsonify(error="Run non trovata"), 404
    if outcome == "active":
        return jsonify(error="Non è possibile eliminare un'analisi in corso."), 409
    return jsonify(deleted=True)

@app.post("/chat")
def chat():
    messages = (request.get_json(silent=True) or {}).get("messages")
    if (not isinstance(messages, list) or not messages or not isinstance(messages[-1], dict) or messages[-1].get("role") != "user"):
        return jsonify(error="Nessun messaggio da elaborare."), 400

    clean_messages = []
    for message in messages[-20:]:
        if not isinstance(message, dict) or message.get("role") not in ("user", "assistant"):
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            clean_messages.append({"role": message["role"], "content": content.strip()[:4000]})
    if not clean_messages or clean_messages[-1]["role"] != "user":
        return jsonify(error="Nessun messaggio da elaborare."), 400

    chat_model = os.environ.get("KB_LLM_CHAT", LLM_CHAT)
    payload = {
        "model": chat_model,
        "stream": True,
        "messages": [{"role": "system", "content": (
            "Sei Koby, l'assistente virtuale della piattaforma di Data Quality per Knowledge Base. "
            "Rispondi in modo chiaro, sintetico e in italiano. "
            "Dai priorità assoluta ai documenti della Knowledge Base e alle metriche del sistema (Copertura, Ridondanza, Coerenza, Qualità della Segmentazione). "
            "Se la domanda riguarda argomenti esterni non presenti nei documenti, dichiara brevemente che esula dal tuo ambito senza fare ipotesi o tirare a indovinare.")}] + clean_messages
    }
    try:
        response = requests.post(f"{OLLAMA_URL.rstrip('/')}/api/chat", json=payload, stream=True, timeout=(5, 120))
        response.raise_for_status()
    except requests.RequestException as re:
        return jsonify(error=f"Ollama non raggiungibile o modello {chat_model} non installato ({re})."), 503

    def stream_answer():
        try:
            for line in response.iter_lines():
                if not line:
                    continue
                piece = json.loads(line)
                if "error" in piece:
                    yield f"\n[Errore Ollama: {piece['error']}]"
                    break
                yield piece.get("message", {}).get("content", "")
                if piece.get("done"):
                    break
        except (json.JSONDecodeError, requests.RequestException) as jre:
            app.logger.exception("Errore durante lo streaming della chat")
            yield f"\n[Errore nella risposta: {jre}]"
        finally:
            response.close()

    return Response(stream_with_context(stream_answer()), mimetype="text/plain; charset=utf-8", headers={"Cache-Control": "no-cache, no-store", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", debug=os.environ.get("FLASK_DEBUG") == "1", use_reloader=True)

