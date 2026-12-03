import numpy as np
import urllib.request
import urllib.error
import argparse
import json
import math
import random
import time
import re
from collections import Counter
from pathlib import Path
import database
from utils import (MODES, SEGMENTATION_JUDGE, DB_PATH, LLM_JUDGE, OLLAMA_URL, CLASSES, NON_AUTONOMOUS, 
                   _STOP_END, get_int, get_float, read_jsonl, _snippet)
from judgement import parsing_class, classify_chunk, UnavailableJudge

'''
    Qualità della segmentazione
'''

MIN_LLM_FOR_ESTIMATE = 10

def length_stats(lengths, l_min, l_max):
    arr = np.asarray(lengths, dtype=float)
    n = len(arr)
    n_short, n_long = int((arr < l_min).sum()), int((arr > l_max).sum())
    counts, edges = np.histogram(arr, bins=20)
    p5, p25, p75, p95 = (float(v) for v in np.percentile(arr, [5, 25, 75, 95]))
    return {
        "min": int(arr.min()), "max": int(arr.max()), "mean": float(arr.mean()), "median": float(np.median(arr)),
        "p5": p5, "p25": p25, "p75": p75, "p95": p95,
        "l_min": l_min, "l_max": l_max, "n_short": n_short, "n_long": n_long,
        "gl_short": n_short / n, "gl_long": n_long / n, "gl": (n_short + n_long) / n,
        "hist": {
            "edges": [float(e) for e in edges], 
            "counts": [int(c) for c in counts]
        }
    }

'''
    Motivi per cui un chunk sembra troncato o privo di contesto 
    - []: nessun sospetto
'''
def truncation_signals(text):
    t = (text or "").strip()
    if not t:
        return ["vuoto"]
    reasons = []

    first_letter = re.search(r"[^\W\d_]", t)
    if t[0] in ",;)]}":
        reasons.append("inizia a metà frase")
    elif first_letter and first_letter.group().islower() and not t[:first_letter.start()].strip(" \t\n\"'“«(["):
        reasons.append("inizia a metà frase")           # lettera minuscola, senza numero/punto elenco davanti

    last_line = t.splitlines()[-1].strip()
    last = t[-1]
    last_word = (re.findall(r"[^\W\d_]+", last_line.lower()) or [""])[-1]
    if last in "-–—":
        reasons.append("termina con parola spezzata")
    elif last in ",;(/&":
        reasons.append("termina a metà frase")
    elif last.isalnum() and (last_word in _STOP_END or len(last_line) >= 80):
        reasons.append("termina a metà frase")          # connettivo finale o riga lunga senza punteggiatura

    if t.count("(") > t.count(")") or t.count("“") > t.count("”") or t.count('"') % 2 == 1:
        reasons.append("parentesi o virgolette non chiuse")
    return reasons

# Intervallo di confidenza al 95% di una proporzione (Wilson)
def wilson(successes, total, z_score = 1.96):
    if total == 0:
        return None
    p = successes / total
    denom = 1 + z_score * z_score / total
    centre = (p + z_score * z_score / (2 * total)) / denom
    half = z_score * math.sqrt(p * (1 - p) / total + z_score * z_score / (4 * total * total)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]

''' 
    Step 1) Lunghezze e segnali euristici 
    - Return (result, ctx)
'''
def compute_segmentation(chunks_path, l_min = None, l_max = None, weights = (0.5, 0.5), judge = None, 
                         llm_sample = 100, seed = 0, progress = None):
    started = time.perf_counter()
    chunks = read_jsonl(chunks_path)
    if not chunks:
        raise ValueError(f"Nessun chunk in {chunks_path}")
    for c in chunks:
        if "text" not in c or "chunk_id" not in c or "doc_id" not in c:
            raise ValueError(f"Ogni chunk deve avere i campi chunk_id, doc_id, text.")
    n = len(chunks)

    chunk_size = next((c["chunk_size"] for c in chunks if isinstance(c.get("chunk_size"), int)), None)
    l_min = int(l_min) if l_min else (int(0.2 * chunk_size) if chunk_size else 100)
    l_max = int(l_max) if l_max else (chunk_size or 1000)
    if l_min >= l_max:
        raise ValueError(f"l_min deve essere minore di l_max.")

    if progress:
        progress("lunghezze e euristiche", None, None)
    lengths = [len(c["text"]) for c in chunks]
    stats = length_stats(lengths, l_min, l_max)

    rows, reason_count, suspects = [], Counter(), []
    for c, length in zip(chunks, lengths):
        reasons = truncation_signals(c["text"])
        reason_count.update(reasons)
        rows.append({"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "length": length,
                     "too_short": length < l_min, "too_long": length > l_max, "suspect": bool(reasons),
                     "reasons": reasons, "snippet": _snippet(c["text"], 200)})
        if reasons:
            suspects.append(len(rows) - 1)
    n_suspect = len(suspects)

    order = list(range(n))
    random.Random(seed).shuffle(order)              # campione casuale
    sample = [] if not judge else (order if llm_sample is None else order[:max(0, int(llm_sample))])

    ranked = sorted(range(n), key=lambda i: (-len(rows[i]["reasons"]), rows[i]["length"]))
    ex = lambda idx: [{
        k: rows[i][k] for k in ("chunk_id", "doc_id", "length", "reasons", "snippet")
    } for i in idx]
    by_len = sorted(range(n), key=lambda i: rows[i]["length"])

    result = {
        "params": {
            "l_min": l_min, "l_max": l_max, "weights": list(weights),
            "judge": judge, "llm_sample": llm_sample, "seed": seed
        },
        "summary": {
            "n_chunks": n, "n_documents": len({c["doc_id"] for c in chunks}),
            "chunk_size": chunk_size, "seconds": 0.0
        },
        "lengths": stats,
        "truncation": {
            "heuristic": {
                "n_suspect": n_suspect, "gt_h": n_suspect / n, "reasons": dict(reason_count)
            },
            "llm": {
                "enabled": bool(sample), "planned": len(sample), "n_classified": 0, "n_valid": 0, "n_invalid": 0,
                "counts": {k: 0 for k in CLASSES}, "gt": None, "ci": None
            },
            "gt": None, 
            "source": "heuristic"
        },
        "g": None,
        "examples": {
            "suspect": ex([i for i in ranked if rows[i]["suspect"]][:30]),
            "short": ex(by_len[:10]), "long": ex(by_len[::-1][:10])
        },
        "classified": [],
        "warnings": []
    }
    ctx = {
        "chunks": chunks, "rows": rows, 
        "sample": sample, "n": n, "started": started
    }
    return result, ctx

''''
    Step 2) St, S, gli avvisi
    - idempotente: richiamabile dopo ogni giudizio
'''
def finalize(result, ctx, classified, final = True):
    n = ctx["n"]
    result["warnings"] = [w for w in result["warnings"] if not w.startswith("Segmentazione: ")]
    trunc, llm = result["truncation"], result["truncation"]["llm"]

    valid = [c for c in classified if c["classe"] in CLASSES]
    counts = Counter(c["classe"] for c in valid)
    non_aut = sum(counts[k] for k in NON_AUTONOMOUS)
    gt_llm = non_aut / len(valid) if valid else None
    llm.update(n_classified=len(classified), n_valid=len(valid), n_invalid=len(classified) - len(valid),
               counts={k: counts.get(k, 0) for k in CLASSES}, gt=gt_llm,
               ci=wilson(non_aut, len(valid)) if (gt_llm is not None and len(valid) < n) else None)

    use_llm = llm["enabled"] and len(valid) >= min(MIN_LLM_FOR_ESTIMATE, max(llm["planned"], 1))
    gt = gt_llm if use_llm else trunc["heuristic"]["gt_h"]
    trunc.update(gt=gt, source="llm" if use_llm else "heuristic")

    gl = result["lengths"]["gl"]
    weights = result["params"]["weights"]
    w1, w2 = (max(0.0, float(x)) for x in weights[:2])
    total = w1 + w2
    if total <= 0:
        w1, w2, total = 1.0, 1.0, 2.0
    w1, w2 = w1 / total, w2 / total
    g = 1 - (w1 * gl + w2 * gt)
    g = min(1.0, max(0.0, g))
    result["g"] = {
        "value": g, "provisional": bool(llm["enabled"] and not final),
        "weights": {"w1": w1, "w2": w2}, "terms": {"gl": gl, "gt": gt}
    }
    result["summary"].update(gl=gl, gt=gt, gt_source=trunc["source"], g=g)

    # Giudizi "non autonomi" per primi
    result["classified"] = sorted(classified, key=lambda c: (c["classe"] == "autonomo", c["index"]))[:80]

    if final:
        if llm["enabled"] and not valid:
            result["warnings"].append("Segmentazione: il giudice non ha restituito risposte valide; St si basa solo sulle euristiche.")
        elif llm["n_invalid"]:
            result["warnings"].append(f"Segmentazione: {llm['n_invalid']} risposte del giudice non valide (escluse da St).")
        if use_llm and len(valid) < n:
            lo, hi = llm["ci"] or (gt_llm, gt_llm)
            result["warnings"].append(f"Segmentazione: St stimato su un campione casuale di {len(valid)}/{n} chunk (intervallo 95%: {lo:.0%}-{hi:.0%}).")
    return result

_SCHEMA = """
    CREATE TABLE IF NOT EXISTS seg_runs (
        id integer primary key autoincrement,
        kb_name text not null, 
        created_at text not null, 
        finished_at text,
        status text not null default 'running',          -- running | judging | done | failed
        stage text, 
        source_path text, 
        params_json text,
        n_chunks integer, 
        n_documents integer,
        gl real, 
        gt real, 
        gt_source text, 
        g real,
        seconds real, 
        error text, 
        result_json text
    );
    CREATE INDEX IF NOT EXISTS idx_seg_runs_kb ON seg_runs(kb_name, created_at);
    CREATE TABLE IF NOT EXISTS seg_chunks (
        run_id integer not null references seg_runs(id) on delete cascade,
        chunk_id text, 
        doc_id text, 
        length integer, 
        too_short integer, 
        too_long integer,
        suspect integer, 
        reasons text, 
        llm_class text, 
        llm_reason text, 
        snippet text
    );
    CREATE INDEX IF NOT EXISTS idx_seg_chunks_run ON seg_chunks(run_id, chunk_id);
"""

def init_db(db_path = DB_PATH):
    with database.connect(db_path) as conn:
        conn.executescript(_SCHEMA)
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(seg_runs)")}
        tables = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "seg_docs" in tables:
            conn.execute("DROP TABLE seg_docs")

        legacy_columns = {"ca", "dataset_dir"} & columns
        if not legacy_columns:
            return

        for row in conn.execute("SELECT id, gl, gt, params_json, result_json FROM seg_runs").fetchall():
            try:
                params = json.loads(row["params_json"] or "null")
            except (TypeError, ValueError):
                params = None
            try:
                result = json.loads(row["result_json"] or "null")
            except (TypeError, ValueError):
                result = None
            summary = result_params = score = None
            if isinstance(params, dict):
                for key in ("ca_combine", "dataset_dir", "min_ca_doc"):
                    params.pop(key, None)
            if isinstance(result, dict):
                result.pop("acquisition", None)
                summary = result.get("summary")
                if isinstance(summary, dict):
                    summary.pop("ca", None)
                result_params = result.get("params")
                if isinstance(result_params, dict):
                    for key in ("ca_combine", "dataset_dir", "min_ca_doc"):
                        result_params.pop(key, None)
                score = result.get("g")
                if isinstance(result.get("warnings"), list):
                    result["warnings"] = [warning for warning in result["warnings"] if not re.search(r"\bCa\b", str(warning), re.IGNORECASE)]

            old_weights = score.get("weights") if isinstance(score, dict) else None
            if isinstance(old_weights, dict):
                raw_w1, raw_w2 = old_weights.get("w1", 0.5), old_weights.get("w2", 0.5)
            else:
                saved_weights = params.get("weights") if isinstance(params, dict) else None
                raw_w1, raw_w2 = (saved_weights[:2] if isinstance(saved_weights, list) and len(saved_weights) >= 2 else (0.5, 0.5))
            
            w1, w2 = max(0.0, float(raw_w1)), max(0.0, float(raw_w2))
            weight_total = w1 + w2
            w1, w2 = (w1 / weight_total, w2 / weight_total) if weight_total else (0.5, 0.5)
            if isinstance(params, dict):
                params["weights"] = [w1, w2]
            if isinstance(result_params, dict):
                result_params["weights"] = [w1, w2]

            score_value = None
            if row["gl"] is not None and row["gt"] is not None:
                score_value = min(1.0, max(0.0, 1 - (w1 * row["gl"] + w2 * row["gt"])))
            if isinstance(result, dict):
                if score_value is None:
                    result.pop("g", None)
                else:
                    result["g"] = {
                        **(score if isinstance(score, dict) else {}), "value": score_value, "weights": {"w1": w1, "w2": w2}, 
                        "terms": {"gl": row["gl"], "gt": row["gt"]}}
                    if isinstance(summary, dict):
                        summary["g"] = score_value
            conn.execute("UPDATE seg_runs SET params_json=?, result_json=?, g=? WHERE id=?",
                         (database.dumps(params) if isinstance(params, dict) else row["params_json"],
                          database.dumps(result) if isinstance(result, dict) else row["result_json"], score_value, row["id"]))

        for column in ("ca", "dataset_dir"):
            if column in legacy_columns:
                conn.execute(f"ALTER TABLE seg_runs DROP COLUMN {column}")

def create_run(db_path, kb_name, source_path, params):
    init_db(db_path)
    with database.connect(db_path) as conn:
        cur = conn.execute("INSERT INTO seg_runs (kb_name, created_at, status, stage, source_path, params_json) "
                           "VALUES (?, ?, 'running', 'avvio', ?, ?)",
                           (kb_name, database._now(), str(source_path), database.dumps(params)))
        return cur.lastrowid

def _set_stage(db_path, run_id, stage):
    with database.connect(db_path) as conn:
        conn.execute("UPDATE seg_runs SET stage = ? WHERE id = ?", (stage, run_id))

def _fail(db_path, run_id, error):
    with database.connect(db_path) as conn:
        conn.execute("UPDATE seg_runs SET status='failed', stage='errore', error=?, finished_at=? WHERE id=?",
                     (str(error), database._now(), run_id))

def mark_interrupted(db_path = DB_PATH):
    """All'avvio del server: le run rimaste 'running'/'judging' non hanno più un thread che le porta avanti."""
    init_db(db_path)
    with database.connect(db_path) as conn:
        conn.execute("UPDATE seg_runs SET status='failed', stage='interrotta', finished_at=?, "
                     "error='Interrotta: il server è stato riavviato durante l''esecuzione' "
                     "WHERE status IN ('running', 'judging')", (database._now(),))

def _stage_finish(status, stage):
    return (stage or ("completato" if status == "done" else status)), (database._now() if status == "done" else None)

def _save_first(db_path, run_id, result, ctx, status, stage = None):
    stage, finished = _stage_finish(status, stage)
    s = result["summary"]
    with database.connect(db_path) as conn:
        conn.execute("UPDATE seg_runs SET status=?, stage=?, finished_at=?, n_chunks=?, n_documents=?, gl=?, gt=?, gt_source=?, "
                      "g=?, seconds=?, result_json=? WHERE id=?",
                      (status, stage, finished, s["n_chunks"], s["n_documents"], s["gl"], s["gt"], s["gt_source"], s["g"], s["seconds"], database.dumps(result), run_id))
        conn.execute("DELETE FROM seg_chunks WHERE run_id = ?", (run_id,))
        conn.executemany("INSERT INTO seg_chunks VALUES (?,?,?,?,?,?,?,?,NULL,NULL,?)",
                         [(run_id, r["chunk_id"], r["doc_id"], r["length"], int(r["too_short"]), int(r["too_long"]),
                           int(r["suspect"]), "; ".join(r["reasons"]), r["snippet"]) for r in ctx["rows"]])

def _save_update(db_path, run_id, result, new_items, status, stage = None):
    stage, finished = _stage_finish(status, stage)
    s = result["summary"]
    with database.connect(db_path) as conn:
        conn.execute("UPDATE seg_runs SET status=?, stage=?, finished_at=?, gt=?, gt_source=?, g=?, seconds=?, "
                     "result_json=? WHERE id=?",
                     (status, stage, finished, s["gt"], s["gt_source"], s["g"], s["seconds"], database.dumps(result), run_id))
        conn.executemany("UPDATE seg_chunks SET llm_class=?, llm_reason=? WHERE run_id=? AND chunk_id=?",
                         [(i["classe"], i["motivo"], run_id, i["chunk_id"]) for i in new_items])

def run_segmentation(chunks_path, kb_name = None, l_min = None, l_max = None, weights = (0.5, 0.5), judge = None, ollama_url = OLLAMA_URL, 
                     llm_sample = 100, seed = 0, db_path = DB_PATH, run_id = None, progress = None):
    kb_name = kb_name or Path(chunks_path).stem.removeprefix("chunks_")
    if run_id is None:
        run_id = create_run(db_path, kb_name, chunks_path, {"l_min": l_min, "l_max": l_max, "weights": list(weights), "judge": judge, "llm_sample": llm_sample})

    def report(stage, done=None, total=None):
        _set_stage(db_path, run_id, stage + (f" {done}/{total}" if total else ""))
        if progress:
            progress(stage, done, total)

    try:
        _set_stage(db_path, run_id, "avvio")
        result, ctx = compute_segmentation(chunks_path, l_min, l_max, weights, judge, llm_sample, seed, report)
        sample = ctx["sample"]
        will_judge = bool(judge and sample)
        finalize(result, ctx, [], final=not will_judge)
        result["summary"]["seconds"] = round(time.perf_counter() - ctx["started"], 1)

        if not will_judge:
            _save_first(db_path, run_id, result, ctx, "done")
            return run_id, result

        _save_first(db_path, run_id, result, ctx, "judging", f"classificazione LLM 0/{len(sample)}")
        classified = []
        try:
            for n, idx in enumerate(sample, 1):
                chunk = ctx["chunks"][idx]
                classe, motivo = classify_chunk(chunk["text"], judge, ollama_url)
                item = {
                    "index": idx, "chunk_id": chunk["chunk_id"], "doc_id": chunk["doc_id"], "classe": classe,
                    "motivo": motivo, "snippet": _snippet(chunk["text"], 200)
                }
                classified.append(item)
                finalize(result, ctx, classified, final=False)
                result["summary"]["seconds"] = round(time.perf_counter() - ctx["started"], 1)
                _save_update(db_path, run_id, result, [item], "judging", f"classificazione LLM {n}/{len(sample)}")
                if progress:
                    progress("classificazione LLM", n, len(sample))
        except UnavailableJudge as uj:
            result["warnings"].append(f"Classificazione LLM interrotta: {uj}")

        finalize(result, ctx, classified, final=True)
        result["summary"]["seconds"] = round(time.perf_counter() - ctx["started"], 1)
        _save_update(db_path, run_id, result, [], "done")
    except Exception as exc:
        _fail(db_path, run_id, f"{type(exc).__name__}: {exc}")
        raise
    return run_id, result


_LIST_COLS = ("id, kb_name, created_at, finished_at, status, stage, n_chunks, n_documents, gl, gt, gt_source, "
              "g, seconds, error")


def list_runs(db_path = DB_PATH, kb_name = None, limit = 50):
    init_db(db_path)
    sql, args = f"SELECT {_LIST_COLS} FROM seg_runs", []
    if kb_name:
        sql += " WHERE kb_name = ?"
        args.append(kb_name)
    with database.connect(db_path) as conn:
        return [dict(r) for r in conn.execute(sql + " ORDER BY id DESC LIMIT ?", args + [int(limit)])]

''' 
    Run con parametri e risultato già deserializzati
    - None se non esiste
    - result None finché non c'è
'''
def get_run(db_path, run_id):
    init_db(db_path)
    with database.connect(db_path) as conn:
        row = conn.execute("SELECT * FROM seg_runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        return None
    run = dict(row)
    run["params"] = json.loads(run.pop("params_json") or "null")
    run["result"] = json.loads(run.pop("result_json") or "null")
    return run

# Andamento nel tempo di Sl, St, S di una KB
def history(db_path, kb_name):
    init_db(db_path)
    with database.connect(db_path) as conn:
        return [dict(r) for r in conn.execute("SELECT id, created_at, gl, gt, gt_source, g "
                                              "FROM seg_runs WHERE kb_name = ? AND status = 'done' "
                                              "ORDER BY created_at", (kb_name,))]

# Righe per chunk (lunghezza, flag, motivi, classe LLM)
def chunk_rows(db_path, run_id, only_flagged = True, limit = 200):
    sql = "SELECT * FROM seg_chunks WHERE run_id = ?"
    if only_flagged:
        sql += " AND (too_short = 1 OR too_long = 1 OR suspect = 1 OR llm_class IN ('parziale', 'ambiguo'))"
    with database.connect(db_path) as conn:
        return [dict(r) for r in conn.execute(sql + " LIMIT ?", (run_id, int(limit)))]

def delete_run(db_path, run_id):
    init_db(db_path)
    with database.connect(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        run = conn.execute("SELECT status FROM seg_runs WHERE id = ?", (run_id,)).fetchone()
        if run is None:
            return "not_found"
        if run["status"] in ("running", "judging"):
            return "active"
        conn.execute("DELETE FROM seg_chunks WHERE run_id = ?", (run_id,))
        conn.execute("DELETE FROM seg_runs WHERE id = ?", (run_id,))
    return "deleted"

def register_segmentation(app, db_path, output_dir, executor):
    from flask import jsonify, request

    output_dir = Path(output_dir)
    init_db(db_path)
    mark_interrupted(db_path)

    def clamp(v, lo, hi):
        return max(lo, min(hi, v))

    def parse(form):
        mode = form.get("mode")
        if mode not in MODES or not (output_dir / f"chunks_{mode}.jsonl").is_file():
            return None, None, "Sorgente chunk non valida o file non trovato in output/."
        l_min, l_max = get_int(form, "l_min", 0), get_int(form, "l_max", 0)
        l_min, l_max = clamp(l_min, 0, 100000) or None, clamp(l_max, 0, 100000) or None
        if l_min and l_max and l_min >= l_max:
            return None, None, "l_min deve essere minore di l_max."
        kwargs = {
            "kb_name": (form.get("kb_name") or "demo").strip()[:60] or "demo",
            "l_min": l_min, "l_max": l_max,
            "weights": tuple(clamp(get_float(form, k, 0.5), 0.0, 1.0) for k in ("w_gl", "w_gt")),
            "judge": ((form.get("judge_model") or LLM_JUDGE).strip()[:80] if form.get("use_judge") == "on" else None),
            "llm_sample": clamp(get_int(form, "llm_sample", 100), 1, 2000)
        }
        return mode, kwargs, None

    def job(run_id, chunks_path, kwargs):
        try:
            run_segmentation(chunks_path, run_id=run_id, db_path=db_path, **kwargs)
        except Exception:     # lo stato 'failed' è già nel DB
            app.logger.exception("Segmentazione %s fallita", run_id)

    @app.post("/api/segmentation/run")
    def api_segmentation_run():
        mode, kwargs, error = parse(request.form)
        if error:
            return jsonify(error=error), 400
        chunks_path = str(output_dir / f"chunks_{mode}.jsonl")
        run_id = create_run(db_path, kwargs["kb_name"], chunks_path, {**kwargs, "mode": mode})
        _set_stage(db_path, run_id, "in coda")
        executor.submit(job, run_id, chunks_path, kwargs)
        return jsonify(run_id=run_id), 202

    def no_store(response):
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/segmentation/runs")
    def api_segmentation_runs():
        return no_store(jsonify(list_runs(db_path, limit=15)))

    @app.get("/api/segmentation/runs/<int:run_id>")
    def api_segmentation_detail(run_id):
        run = get_run(db_path, run_id)
        if run is None:
            return jsonify(error="Run non trovata"), 404
        return no_store(jsonify(run))

    @app.delete("/api/segmentation/runs/<int:run_id>")
    def api_segmentation_delete(run_id):
        outcome = delete_run(db_path, run_id)
        if outcome == "not_found":
            return jsonify(error="Run non trovata"), 404
        if outcome == "active":
            return jsonify(error="Non è possibile eliminare una run in corso."), 409
        return no_store(jsonify(deleted=True))

