import json
import sqlite3
import numpy as np
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from utils import DB_PATH

SCHEMA = """
    CREATE TABLE IF NOT EXISTS runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        kb_name TEXT NOT NULL,
        created_at TEXT NOT NULL,
        finished_at TEXT,
        status TEXT NOT NULL DEFAULT 'running',      -- running | done | failed
        stage TEXT,
        source_path TEXT,
        params_json TEXT,
        n_chunks INTEGER, n_analyzed INTEGER, n_fragments INTEGER, n_documents INTEGER,
        cp_kb REAL,                                  -- Cp(kb) sugli argomenti attesi
        n_areas_under INTEGER,                       -- cluster sottorappresentati
        redundancy_r REAL,                           -- R
        coherence_c_pairs REAL, coherence_c_chunks REAL, coherence REAL,
        seconds REAL,
        error TEXT,
        result_json TEXT,
        plot_json TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_runs_kb ON runs(kb_name, created_at);

    CREATE TABLE IF NOT EXISTS coverage_areas (
        run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
        cluster INTEGER, name TEXT, terms TEXT, n_chunks INTEGER, share REAL, density REAL,
        n_docs INTEGER, top_doc TEXT, status TEXT
    );
    CREATE TABLE IF NOT EXISTS coverage_topics (
        run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
        area TEXT, topic TEXT, best_sim REAL, best_chunk TEXT, covered INTEGER
    );
    CREATE TABLE IF NOT EXISTS redundancy_sweep (
        run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
        threshold REAL, guarded INTEGER, redundant_chunks INTEGER, r REAL,
        n_groups INTEGER, max_group_size INTEGER, redundancy_rate REAL
    );
    CREATE TABLE IF NOT EXISTS redundancy_groups (
        run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
        group_idx INTEGER, size INTEGER, chunk_id TEXT, doc_id TEXT, snippet TEXT
    );
    CREATE TABLE IF NOT EXISTS coherence_pairs (
        run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
        chunk_a TEXT, chunk_b TEXT, sim REAL, cross_doc INTEGER, numeric_diff INTEGER,
        judged INTEGER, relation TEXT, explanation TEXT, text_a TEXT, text_b TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_cov_areas_run ON coverage_areas(run_id);
    CREATE INDEX IF NOT EXISTS idx_cov_topics_run ON coverage_topics(run_id);
    CREATE INDEX IF NOT EXISTS idx_red_sweep_run ON redundancy_sweep(run_id);
    CREATE INDEX IF NOT EXISTS idx_red_groups_run ON redundancy_groups(run_id);
    CREATE INDEX IF NOT EXISTS idx_coh_pairs_run ON coherence_pairs(run_id);
"""

DETAIL_TABLES = ("coverage_areas", "coverage_topics", "redundancy_sweep", "redundancy_groups", "coherence_pairs")

_LIST_COLS = (
    "id, kb_name, created_at, finished_at, status, stage, n_chunks, n_analyzed, cp_kb, "
    "n_areas_under, redundancy_r, coherence_c_pairs, coherence_c_chunks, coherence, seconds, error"
)

def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def _default(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        val = float(o)
        return val if np.isfinite(val) else None
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Oggetto non serializzabile in JSON: {type(o).__name__}.")

def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, default=_default)

@contextmanager
def connect(path=DB_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA busy_timeout = 30000")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def init_db(path=DB_PATH):
    with connect(path) as conn:
        conn.executescript(SCHEMA)


# Lifecycle run
def create_run(db_path, kb_name, source_path, params):
    init_db(db_path)
    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO runs (kb_name, created_at, status, stage, source_path, params_json) VALUES (?, ?, 'running', 'avvio', ?, ?)", (kb_name, _now(), str(source_path), dumps(params))
        )
        return cur.lastrowid

def set_stage(db_path, run_id, stage):
    with connect(db_path) as conn:
        conn.execute("UPDATE runs SET stage = ? WHERE id = ?", (stage, run_id))

def fail_run(db_path, run_id, error):
    with connect(db_path) as conn:
        conn.execute(
            "UPDATE runs SET status = 'failed', stage = 'errore', error = ?, finished_at = ? WHERE id = ?", (str(error), _now(), run_id),
        )

def _coherence_rows(run_id, coh):
    return [
        (run_id, c["a"], c["b"], c["sim"], int(c["cross_doc"]), int(c["numeric_diff"]), int(c["to_judge"]), c.get("relation"), c.get("explanation"), c["ta"], c["tb"])
        for c in coh["candidates"]
    ]

def _stage_and_finish(status, stage):
    final_stage = stage or ("completato" if status == "done" else status)
    finished_at = _now() if status == "done" else None
    return final_stage, finished_at

def save_results(db_path, run_id, result, status="done", stage=None):
    cov, red, coh, summ = result["copertura"], result["ridondanza"], result["coerenza"], result["summary"]
    plot = result.get("plot")
    light = {k: v for k, v in result.items() if k != "plot"}
    stage, finished = _stage_and_finish(status, stage)

    with connect(db_path) as conn:
        conn.execute(
            "UPDATE runs SET status=?, stage=?, finished_at=?, n_chunks=?, n_analyzed=?, n_fragments=?, n_documents=?, cp_kb=?, n_areas_under=?, "
            "redundancy_r=?, coherence_c_pairs=?, coherence_c_chunks=?, coherence=?, seconds=?, result_json=?, plot_json=? WHERE id=?",
            (
                status, stage, finished, summ["n_chunks"], summ["n_analyzed"], summ["n_fragments"], summ["n_documents"], cov["summary"].get("cp_kb_topics"), cov["summary"].get("n_under", 0),
                red["R"], coh.get("C_pairs"), coh.get("C_chunks"), coh.get("coerenza"), summ["seconds"], dumps(light), dumps(plot) if plot is not None else None, run_id
            )
        )

        # Nuovo salvataggio sulla stessa run: ripulisco i dettagli precedenti
        for table in DETAIL_TABLES:
            conn.execute(f"DELETE FROM {table} WHERE run_id = ?", (run_id,))

        conn.executemany(
            "INSERT INTO coverage_areas VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(run_id, a["cluster"], a["name"], ", ".join(a["terms"]), a["size"], a["share"], a["density"], a["n_docs"], a["top_doc"], a["status"]) for a in cov.get("areas", [])]
        )

        topics_block = cov.get("topics")
        if topics_block and topics_block.get("topics"):
            conn.executemany(
                "INSERT INTO coverage_topics VALUES (?,?,?,?,?,?)",
                [(run_id, t["area"], t["topic"], t["best_sim"], t["best_chunk"], int(t["covered"])) for t in topics_block["topics"]]
            )

        for guarded, rows in ((1, red.get("sweep", [])), (0, red.get("sweep_raw", []))):
            if rows:
                conn.executemany(
                    "INSERT INTO redundancy_sweep VALUES (?,?,?,?,?,?,?,?)",
                    [(run_id, m["threshold"], guarded, m["redundant_chunks"], m["redundant_chunk_share"], m["n_groups"], m["max_group_size"], m["redundancy_rate"],) for m in rows]
                )

        group_rows = [
            (run_id, gi, g["size"], m["id"], m["doc"], m["text"])
            for gi, g in enumerate(red.get("groups", []))
            for m in g.get("members", [])
        ]
        if group_rows:
            conn.executemany("INSERT INTO redundancy_groups VALUES (?,?,?,?,?,?)", group_rows)

        coh_rows = _coherence_rows(run_id, coh)
        if coh_rows:
            conn.executemany("INSERT INTO coherence_pairs VALUES (?,?,?,?,?,?,?,?,?,?,?)", coh_rows)

def update_coherence(db_path, run_id, result, status="judging", stage=None):
    coh = result["coerenza"]
    light = {k: v for k, v in result.items() if k != "plot"}
    stage, finished = _stage_and_finish(status, stage)
    plot_dump = dumps(result["plot"]) if (status == "done" and result.get("plot") is not None) else None

    with connect(db_path) as conn:
        if plot_dump is not None:
            conn.execute(
                "UPDATE runs SET status=?, stage=?, finished_at=?, coherence_c_pairs=?, coherence_c_chunks=?, coherence=?, seconds=?, result_json=?, plot_json=? WHERE id=?",
                (status, stage, finished, coh.get("C_pairs"), coh.get("C_chunks"), coh.get("coerenza"), result["summary"]["seconds"], dumps(light), plot_dump, run_id)
            )
        else:
            conn.execute(
                "UPDATE runs SET status=?, stage=?, finished_at=?, coherence_c_pairs=?, coherence_c_chunks=?, coherence=?, seconds=?, result_json=? WHERE id=?",
                (status, stage, finished, coh.get("C_pairs"), coh.get("C_chunks"), coh.get("coerenza"), result["summary"]["seconds"], dumps(light), run_id)
            )

        conn.execute("DELETE FROM coherence_pairs WHERE run_id = ?", (run_id,))
        coh_rows = _coherence_rows(run_id, coh)
        if coh_rows:
            conn.executemany("INSERT INTO coherence_pairs VALUES (?,?,?,?,?,?,?,?,?,?,?)", coh_rows)

def mark_interrupted(db_path):
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute(
            "UPDATE runs SET status='failed', stage='interrotta', finished_at=?, error='Interrotta: il server è stato riavviato durante l''esecuzione' WHERE status IN ('running', 'judging')",
            (_now(),)
        )

# Letture
def list_runs(db_path=DB_PATH, kb_name=None, limit=50):
    init_db(db_path)
    sql, args = f"SELECT {_LIST_COLS} FROM runs", []
    if kb_name:
        sql += " WHERE kb_name = ?"
        args.append(kb_name)
    sql += " ORDER BY id DESC LIMIT ?"
    args.append(int(limit))
    with connect(db_path) as conn:
        return [dict(r) for r in conn.execute(sql, args)]

_GET_COLS_NO_PLOT = (
    "id, kb_name, created_at, finished_at, status, stage, source_path, params_json, "
    "n_chunks, n_analyzed, n_fragments, n_documents, cp_kb, n_areas_under, redundancy_r, "
    "coherence_c_pairs, coherence_c_chunks, coherence, seconds, error, result_json"
)

def get_run(db_path, run_id, with_plot=False):
    cols = "*" if with_plot else _GET_COLS_NO_PLOT
    with connect(db_path) as conn:
        row = conn.execute(f"SELECT {cols} FROM runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        return None
    run = dict(row)
    run["params"] = json.loads(run.pop("params_json") or "null")
    run["result"] = json.loads(run.pop("result_json") or "null")
    if with_plot:
        plot_json = run.pop("plot_json", None)
        run["plot"] = json.loads(plot_json) if plot_json else None
    return run

def run_details(db_path, run_id):
    with connect(db_path) as conn:
        return {
            t: [dict(r) for r in conn.execute(f"SELECT * FROM {t} WHERE run_id = ?", (run_id,))]
            for t in DETAIL_TABLES
        }

def history(db_path, kb_name):
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, created_at, cp_kb, n_areas_under, redundancy_r, coherence_c_pairs, coherence_c_chunks, coherence "
            "FROM runs WHERE kb_name = ? AND status = 'done' ORDER BY created_at",
            (kb_name,)
        )
        return [dict(r) for r in rows]

def quality_trend_runs(db_path=DB_PATH, limit=500):
    with connect(db_path) as conn:
        names = conn.execute(
            "SELECT kb_name, MAX(id) AS latest_id FROM runs GROUP BY kb_name ORDER BY latest_id DESC"
        ).fetchall()
        rows = conn.execute(
            "SELECT id, kb_name, created_at, cp_kb, redundancy_r, coherence "
            "FROM runs WHERE status = 'done' ORDER BY id DESC LIMIT ?",
            (int(limit),)
        ).fetchall()
    return [dict(row) for row in names], [dict(row) for row in reversed(rows)]

def delete_run(db_path, run_id):
    with connect(db_path) as conn:
        run = conn.execute("SELECT status FROM runs WHERE id = ?", (run_id,)).fetchone()
        if run is None:
            return "not_found"
        if run["status"] in ("running", "judging"):
            return "active"
        
        for table in DETAIL_TABLES:
            conn.execute(f"DELETE FROM {table} WHERE run_id = ?", (run_id,))
        conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
    return "deleted"
