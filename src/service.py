import numpy as np
import time
from pathlib import Path
from collections import OrderedDict
import judgement as judge_mode
import database
from content import (summarize_contradiction_candidates, compute_coherence, select_contradiction_candidates,
                     numeric_guard_mask, prepare_chunks, compute_redundancy, sweep_redundancy_thresholds, find_similar_pairs)
from coverage import thematic_coverage
from graph import principal_component_analysis, plot_three_dimensions, plot_histogram
from utils import DB_PATH, EMBEDDING, LLM_JUDGE, OLLAMA_URL, encode_texts, read_jsonl

DEFAULT_THRESHOLDS = (
    0.80, 0.85, 0.90, 0.92, 0.95, 0.98, 0.99
)
_EMB_CACHE: OrderedDict = OrderedDict()             # (embedding, pca) in memoria
_EMB_CACHE_MAX = 3

def _snippet(text, length=110):
    return str(text)[:length].replace("\n", " ")

def _pair_key(pair):
    return f'{pair["a"]}|{pair["b"]}'

def _emit(progress, stage, done=None, total=None):
    if progress:
        progress(stage, done, total)

def _embed_cache(texts, key, model_name):
    if key in _EMB_CACHE:
        _EMB_CACHE.move_to_end(key)
        return _EMB_CACHE[key]
    X = encode_texts(texts, model_name)
    C, explained_variance = principal_component_analysis(X)
    _EMB_CACHE[key] = (X, C, explained_variance)
    while len(_EMB_CACHE) > _EMB_CACHE_MAX:
        _EMB_CACHE.popitem(last=False)
    return _EMB_CACHE[key]

'''
    Step 1) Copertura, Ridondanza, candidati alla Coerenza
'''
def analyze_kb_metrics(chunks_path, redundancy_threshold = 0.92, candidate_threshold = 0.85, min_chunk_chars = 40, num_clusters = 0, max_clusters = 12,
                       min_cluster_share = None, expected_topics = None, topic_threshold = 0.55, numeric_guard = True, max_judge_pairs = 100, max_displayed_pairs = 50,
                       max_duplicate_groups = 50, embedding_model = EMBEDDING, progress_callback = None):

    started = time.perf_counter()
    path = Path(chunks_path)

    chunks = read_jsonl(path)
    if not chunks:
        raise ValueError(f"Nessun chunk in {path}.")

    data = prepare_chunks(chunks, min_chunk_chars)
    texts, ids, n, docs = data["texts"], data["ids"], data["n"], data["docs"]
    doc_names, fragments, n_eff = data["doc_names"], data["fragments"], data["n_effective"]
    if n_eff < 4:
        raise ValueError("Contenuto: almeno quattro chunk validi necessari.")

    _emit(progress_callback, "embedding")
    stat = path.stat()
    X, C, explained_variance = _embed_cache(texts, (str(path), stat.st_mtime, stat.st_size, embedding_model), embedding_model)

    _emit(progress_callback, "similarità")
    thresholds = sorted(set(DEFAULT_THRESHOLDS) | {redundancy_threshold})
    min_sim = min(thresholds[0], candidate_threshold)
    left_indices, right_indices, similarities, nearest = find_similar_pairs(X, data, min_sim)
    similarity_redundancy = np.where(numeric_guard_mask(texts, left_indices, right_indices), similarities, -1.0) if numeric_guard else similarities
    nn = nearest[nearest > -1]

    # 1) Copertura
    _emit(progress_callback, "copertura")
    coverage = thematic_coverage(X, C, texts, ids, docs, doc_names, fragments, num_clusters, max_clusters, 
                                 min_cluster_share, expected_topics, embedding_model, topic_threshold)
    labels = coverage.pop("labels")
    cov_plot = coverage.pop("plot")

    # 2) Ridondanza
    _emit(progress_callback, "ridondanza")
    red_metrics, groups, edges = compute_redundancy(redundancy_threshold, left_indices, right_indices, similarity_redundancy, docs, n, n_eff)
    sweep = sweep_redundancy_thresholds(thresholds, left_indices, right_indices, similarity_redundancy, docs, n, n_eff)
    sweep_raw = sweep_redundancy_thresholds(thresholds, left_indices, right_indices, similarities, docs, n, n_eff) if numeric_guard else sweep

    # Ordine dei gruppi: indici di plot["points"] = groups
    groups = sorted(groups, key=len, reverse=True)
    group_by_chunk = {c: g_idx for g_idx, group in enumerate(groups) for c in group}

    redundancy_result = {
        "R": red_metrics["redundant_chunk_share"],
        "metrics": red_metrics,
        "sweep": sweep,
        "sweep_raw": sweep_raw,
        "groups": [{
            "size": len(g),
            "members": [{"id": ids[c], "doc": doc_names[docs[c]], "text": _snippet(texts[c])} for c in g]} for g in groups[:max_duplicate_groups]
        ]
    }

    # 3) Coerenza - candidati
    _emit(progress_callback, "candidati coerenza")
    candidates = select_contradiction_candidates(texts, ids, docs, left_indices, right_indices, similarities, candidate_threshold)
    pairs2judge = candidates if not max_judge_pairs else candidates[:max_judge_pairs]
    n_show = max(max_displayed_pairs, len(pairs2judge))
    coherence = {
        "evaluated": False, "C_pairs": None, "C_chunks": None, "coerenza": None, 
        "metrics": summarize_contradiction_candidates(candidates), "conflicts": [], "candidates": []
    }

    result = {
        "params": {
            "path": path.stem.removeprefix("chunks_"), "threshold": redundancy_threshold, "cand_threshold": candidate_threshold, "min_chars": min_chunk_chars,
            "k": num_clusters, "min_share": coverage["summary"]["threshold"], "numeric_guard": numeric_guard, "topic_threshold": topic_threshold, "max_pairs": max_judge_pairs, "model": embedding_model
        },
        "summary": {
            "n_chunks": n, "n_analyzed": n_eff, "n_fragments": int(fragments.sum()), "n_documents": len(doc_names), "n_candidates": len(candidates), "var3": float(explained_variance[:3].sum()), 
            "seconds": round(time.perf_counter() - started, 1)
        },
        "copertura": coverage,
        "ridondanza": redundancy_result,
        "coerenza": coherence,
        "warnings": [],
        "plot": {
            "variance": [float(value) for value in explained_variance[:3]], "cluster_names": cov_plot["names"], "points": [{"id": ids[i], "doc": doc_names[docs[i]], "x": float(C[i, 0]), "y": float(C[i, 1]), 
                                                                                                                            "z": float(C[i, 2]), "frag": bool(fragments[i]), "cluster": int(labels[i]), 
                                                                                                                            "group": group_by_chunk.get(i, -1), "text": _snippet(texts[i], 90)} for i in range(n)],
            "edges": [[int(i), int(j)] for i, j in edges[:3000]], "cands": [], "cov": cov_plot, "nn": [float(v) for v in nn]
        }
    }
    ctx = {
        "texts": texts, "ids": ids, "candidates": candidates, "pairs_to_judge": pairs2judge, "n_show": n_show, "C": C, "var": explained_variance, "doc_per_chunk": [doc_names[d] for d in docs],
        "fragments": fragments, "groups": groups, "edges": edges, "nn": nn, "threshold": redundancy_threshold, "cand_threshold": candidate_threshold
    }
    return result, ctx

'''
    Step 2) C, Coerenza = 1 - C dalle coppie giudicate e riempimento candidati/conflitti
'''
def apply_coherence_verdict(result, analysis_ctx, judged_pairs, is_final=True):
    coh, texts = result["coerenza"], analysis_ctx["texts"]
    result["warnings"] = [w for w in result["warnings"] if not w.startswith("Coerenza: ")]
    judged_by_key = {_pair_key(p): p for p in judged_pairs}
    planned = {_pair_key(p) for p in analysis_ctx["pairs_to_judge"]}

    def row(p):
        key = _pair_key(p)
        j = judged_by_key.get(key)
        return {
            "key": key,
            "a": p["a"],
            "b": p["b"],
            "sim": p["sim"],
            "cross_doc": p["cross_doc"],
            "numeric_diff": p["numeric_diff"],
            "to_judge": j is not None,
            "pending": j is None and key in planned and not is_final,
            "relation": j["relation"] if j else None,
            "explanation": j.get("explanation", "") if j else "",
            "ta": _snippet(texts[p["i"]]),
            "tb": _snippet(texts[p["j"]])
        }

    shown = analysis_ctx["candidates"][: analysis_ctx["n_show"]]
    coh["candidates"] = [row(p) for p in shown]
    result["plot"]["cands"] = [{"i": p["i"], "j": p["j"], "key": _pair_key(p),
                                "relation": judged_by_key[_pair_key(p)]["relation"] if _pair_key(p) in judged_by_key else None} for p in shown]
    if not judged_pairs:
        return result

    metrics = compute_coherence(judged_pairs, result["summary"]["n_analyzed"], len(analysis_ctx["candidates"]))
    coh.update(metrics)
    coh["conflicts"] = sorted(({"a": p["a"], "b": p["b"], "sim": p["sim"], "cross_doc": p["cross_doc"], 
                                "text_a": texts[p["i"]], "text_b": texts[p["j"]], "relation": p["relation"], 
                                "explanation": p.get("explanation", "")} for p in judged_pairs if p.get("relation") == "contraddizione"), key=lambda c: -c["sim"])
    coh["evaluated"] = metrics["C_pairs"] is not None

    if is_final:
        if metrics["n_judged"] == 0:
            result["warnings"].append("Coerenza: il giudice non ha restituito nessuna risposta valida, C non calcolabile.")
        elif metrics["n_invalid"]:
            result["warnings"].append(f"Coerenza: {metrics['n_invalid']} coppie con risposta del giudice non valida (escluse da C).")
        if metrics.get("n_candidates") and len(judged_pairs) < metrics["n_candidates"]:
            result["warnings"].append(f"Coerenza: C calcolato solo sul {metrics['judged_share']:.0%} dei candidati "
                                      f"({metrics['n_judged']}/{metrics['n_candidates']}); aumentare le coppie da giudicare per un valore completo.")
    return result

def render_analysis_plots(result, analysis_ctx, output_dir, run_id):
    folder = Path(output_dir) / f"run_{run_id}"
    folder.mkdir(parents=True, exist_ok=True)
    judged = {c["key"]: c["relation"] for c in result["coerenza"]["candidates"]}

    # Non tronca le coppie già giudicate (es. se max_pairs > 200)
    limit = max(200, analysis_ctx["n_show"])
    cand_pairs = [
        {"i": p["i"], "j": p["j"], "relation": judged.get(_pair_key(p))}
        for p in analysis_ctx["candidates"][:limit]
    ]

    latent, hist = folder / "latent_space.png", folder / "threshold_calibration.png"
    plot_three_dimensions(analysis_ctx["C"], analysis_ctx["var"], analysis_ctx["doc_per_chunk"], analysis_ctx["groups"], 
                          analysis_ctx["edges"], cand_pairs, analysis_ctx["threshold"], str(latent), frag_mask=analysis_ctx["fragments"])
    plot_histogram(analysis_ctx["nn"], analysis_ctx["threshold"], analysis_ctx["cand_threshold"], str(hist))
    result["figures"] = {
        "latent_space": str(latent),
        "threshold_calibration": str(hist)
    }
    return result

'''
    Step 3) Entry point
'''
def run_kb_analysis(chunks_path, kb_name = None, redundancy_threshold = 0.92, candidate_threshold = 0.85, min_chunk_chars = 40, num_clusters = 0, max_clusters = 12,
                    min_cluster_share = None, expected_topics = None, topic_threshold = 0.55, numeric_guard = True, llm_judge = None, ollama_url = OLLAMA_URL, max_judge_pairs = 100,
                    max_displayed_pairs = 50, max_duplicate_groups = 50, embedding_model = EMBEDDING, db_path = DB_PATH, output_dir = "output", 
                    render_plots = False, progress_callback = None, run_id = None):

    kb_name = kb_name or Path(chunks_path).stem.removeprefix("chunks_")
    judge_model = LLM_JUDGE if llm_judge is True else llm_judge

    if run_id is None:
        params = {
            "threshold": redundancy_threshold,
            "cand_threshold": candidate_threshold,
            "min_chars": min_chunk_chars,
            "k": num_clusters,
            "k_max": max_clusters,
            "min_share": min_cluster_share,
            "expected_topics": expected_topics,
            "topic_threshold": topic_threshold,
            "numeric_guard": numeric_guard,
            "judge": judge_model,
            "max_pairs": max_judge_pairs,
            "model_name": embedding_model
        }
        run_id = database.create_run(db_path, kb_name, chunks_path, params)

    def report(stage, done=None, total=None):
        database.set_stage(db_path, run_id, stage + (f" {done}/{total}" if total else ""))
        if progress_callback:
            progress_callback(stage, done, total)

    started = time.perf_counter()
    try:
        database.set_stage(db_path, run_id, "avvio")
        result, ctx = analyze_kb_metrics(chunks_path, redundancy_threshold, candidate_threshold, min_chunk_chars, num_clusters, max_clusters, min_cluster_share, expected_topics,
            topic_threshold, numeric_guard, max_judge_pairs, max_displayed_pairs, max_duplicate_groups, embedding_model, report)
        pairs = ctx["pairs_to_judge"]
        will_judge = bool(judge_model and pairs)

        if judge_model and not ctx["candidates"]:
            result["coerenza"].update(evaluated=True, C_pairs=0.0, C_chunks=0.0, coerenza=1.0, coerenza_chunks=1.0, n_judged=0, n_invalid=0, n_contradictions=0, n_chunks_in_contradiction=0, n_candidates=0, judged_share=None)
        apply_coherence_verdict(result, ctx, [], is_final=not will_judge)
        result["summary"]["seconds"] = round(time.perf_counter() - started, 1)

        if not will_judge:
            if render_plots:
                report("generazione grafici")
                render_analysis_plots(result, ctx, output_dir, run_id)
            database.save_results(db_path, run_id, result, status="done")
            return run_id, result

        # Risultati immediati già disponibili; poi giudizio coppia per coppia
        database.save_results(db_path, run_id, result, status="judging", stage=f"giudizio LLM 0/{len(pairs)}")
        judged = []
        try:
            for n, pair in enumerate(pairs, 1):
                relation, explanation = judge_mode.judge_pair(ctx["texts"][pair["i"]], ctx["texts"][pair["j"]], 
                                                              model=judge_model, url=ollama_url)
                judged.append({
                    **pair, "relation": relation, "explanation": explanation
                })
                apply_coherence_verdict(result, ctx, judged, is_final=False)
                result["summary"]["seconds"] = round(time.perf_counter() - started, 1)
                database.update_coherence(db_path, run_id, result, status="judging", stage=f"giudizio LLM {n}/{len(pairs)}")
                if progress_callback:
                    progress_callback("giudizio LLM", n, len(pairs))
        except judge_mode.UnavailableJudge as uj:
            result["warnings"].append(f"Giudizio LLM interrotto: {uj}")

        apply_coherence_verdict(result, ctx, judged, is_final=True)
        if render_plots:
            report("generazione grafici")
            render_analysis_plots(result, ctx, output_dir, run_id)
        result["summary"]["seconds"] = round(time.perf_counter() - started, 1)
        database.update_coherence(db_path, run_id, result, status="done")
    except Exception as e:
        database.fail_run(db_path, run_id, f"{type(e).__name__}: {e}")
        raise

    return run_id, result

