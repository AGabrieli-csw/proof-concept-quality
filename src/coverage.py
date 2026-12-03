import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
from typing import Any, TypedDict
from collections import Counter
from utils import EMBEDDING, encode_texts

'''
    Copertura tematica
    - argomento: coperto <=> almeno un chunk con sim > t
    - C(cluster) = (|chunk nel cluster| / totale) >= t: coperto
    - C(area) = |arg attesi presenti| / |arg attesi per 'area'|
    - Copertura = |arg attesi coperti| / |arg attesi totali|
'''

SHARE_FACTOR = 0.5

class ScanRow(TypedDict):
    k: int
    inertia: float
    silhouette: float

def _safe_silhouette(X, labels, sample_size = None, random_state = 0) -> float:
    n_labels = len(np.unique(labels))
    if n_labels < 2 or n_labels >= len(X):
        return -1.0
    return float(silhouette_score(X, labels, sample_size=sample_size, random_state=random_state))

def score_cluster_range(embeddings, max_clusters = 12, n_init = 5, random_state = 0) -> list[ScanRow]:
    n = len(embeddings)
    if n < 3:
        return []
    k_min = 3 if n >= 6 else 2
    k_upper = max(k_min, min(max_clusters, n - 1))
    sample_size = 2000 if n > 2000 else None
    rows: list[ScanRow] = []
    for k in range(k_min, k_upper + 1):
        model = KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(embeddings)
        silhouette = _safe_silhouette(embeddings, model.labels_, sample_size=sample_size, random_state=random_state)
        rows.append({
            "k": k,
            "inertia": float(model.inertia_),
            "silhouette": silhouette
        })
    return rows

def extract_cluster_keywords(texts, cluster_labels, num_clusters, max_keywords = 5) -> list[list[str]]:
    try:
        vectorizer = TfidfVectorizer(max_df=0.5, min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b[^\W\d_]{4,}\b")
        matrix = vectorizer.fit_transform(texts)
        vocabulary = np.array(vectorizer.get_feature_names_out())
        result = []
        for cluster in range(num_clusters):
            mask = cluster_labels == cluster
            if not mask.any():
                result.append([])
                continue

            mean_tfidf = np.asarray(matrix[mask].mean(axis=0)).ravel()
            top_indices = np.argsort(-mean_tfidf)[:max_keywords]
            result.append([str(vocabulary[i]) for i in top_indices if mean_tfidf[i] > 0])
        return result
    except ValueError:
        return [[] for _ in range(num_clusters)]

# Copertura rispetto alla tassonomia - {area: [argomenti attesi]}
def evaluate_topic_coverage(valid_embeddings, valid_chunk_ids, expected_topics, embedding_model = EMBEDDING, similarity_threshold = 0.55) -> dict[str, Any] | None:
    pairs = [(area, topic) for area, topics in expected_topics.items() for topic in topics]
    if not pairs or len(valid_embeddings) == 0:
        return None

    T = encode_texts([t for _, t in pairs], embedding_model)
    sims = T @ valid_embeddings.T
    best = sims.max(axis=1)
    best_idx = sims.argmax(axis=1)

    rows = [{
        "area": area,
        "topic": topic,
        "best_sim": float(best[k]),
        "best_chunk": valid_chunk_ids[int(best_idx[k])],
        "covered": bool(best[k] >= similarity_threshold)} for k, (area, topic) in enumerate(pairs)
    ]

    per_area: dict[str, dict[str, Any]] = {}
    for row in rows:
        entry = per_area.setdefault(row["area"], {"expected": 0, "covered": 0})
        entry["expected"] += 1
        entry["covered"] += int(row["covered"])
    for entry in per_area.values():
        entry["cp"] = entry["covered"] / entry["expected"]

    covered_total = sum(row["covered"] for row in rows)
    return {
        "cp_kb": covered_total / len(rows),
        "n_expected": len(rows),
        "n_covered": covered_total,
        "topic_threshold": similarity_threshold,
        "per_area": per_area,
        "topics": rows,
        "missing": [row for row in rows if not row["covered"]]
    }

# Copertura tematica
def thematic_coverage(embeddings, coords_3d, texts, chunk_ids, doc_indices, doc_names, fragment_mask, num_clusters = 0, max_clusters = 12,
                      min_cluster_share = None, expected_topics = None, embedding_model = EMBEDDING, similarity_threshold = 0.55) -> dict[str, Any]:
    valid_indices = np.where(~fragment_mask)[0]
    n_analyzed = len(valid_indices)
    if n_analyzed < 4:
        raise ValueError(f"Per la copertura servono almeno 4 chunk validi.")

    X_valid = embeddings[valid_indices]
    docs_valid = doc_indices[valid_indices]

    k_scan = score_cluster_range(X_valid, max_clusters)
    auto_k = num_clusters <= 0
    fallback_k = max(2, min(num_clusters if num_clusters > 0 else 3, n_analyzed - 1))
    best_k = max(k_scan, key=lambda item: item["silhouette"])["k"] if k_scan else fallback_k
    selected_k = best_k if auto_k else max(2, min(num_clusters, n_analyzed - 1))

    model = KMeans(n_clusters=selected_k, n_init=10, random_state=0).fit(X_valid)
    labels, centers = model.labels_, model.cluster_centers_

    # Cluster numerati per dimensione decrescente
    order = np.argsort(-np.bincount(labels, minlength=selected_k))
    remap = np.empty(selected_k, dtype=int)
    remap[order] = np.arange(selected_k)
    labels, centers = remap[labels], centers[order]

    normalized_center = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
    cohesion_per_chunk = (X_valid * normalized_center[labels]).sum(axis=1)
    terms = extract_cluster_keywords([texts[i] for i in valid_indices], labels, selected_k)

    sizes = np.bincount(labels, minlength=selected_k)
    shares = sizes / n_analyzed

    positive_shares = shares[shares > 0]
    balance = (float(-(positive_shares * np.log(positive_shares)).sum() / np.log(selected_k)) if selected_k > 1 else 1.0)

    t = min_cluster_share if min_cluster_share is not None else SHARE_FACTOR / selected_k
    multi_doc = len(doc_names) > 1

    cluster_rows = []
    for cluster in range(selected_k):
        mask = labels == cluster
        if not mask.any():
            continue
        document_count = Counter(docs_valid[mask].tolist())
        top_doc, top_doc_count = document_count.most_common(1)[0]
        cluster_rows.append({
            "cluster": cluster, "name": f"C{cluster + 1}", "terms": terms[cluster],
            "size": int(sizes[cluster]),
            "share": float(shares[cluster]),
            "cp": float(shares[cluster]),
            "density": float(cohesion_per_chunk[mask].mean()),
            "n_docs": len(document_count), "top_doc": doc_names[top_doc],
            "top_doc_share": top_doc_count / int(sizes[cluster]),
            "single_doc": bool(multi_doc and len(document_count) == 1),
            "status": "coperta" if shares[cluster] >= t else "sottorappresentata"
        })

    n_unique_labels = len(np.unique(labels))
    silhouette = (float(silhouette_score(X_valid, labels, sample_size=2000 if n_analyzed > 2000 else None, random_state=0))
                  if 2 <= n_unique_labels < n_analyzed else -1.0)

    pair_counts = Counter(zip(labels.tolist(), docs_valid.tolist()))
    document_totals = Counter(docs_valid.tolist())
    top_docs = [doc for doc, _ in document_totals.most_common(30)]
    heatmap = [[pair_counts[(cluster, doc)] for doc in top_docs] for cluster in range(selected_k)]

    centroids_3d = []
    for cluster in range(selected_k):
        mask = labels == cluster
        if mask.any():
            xyz = coords_3d[valid_indices[mask]]
            centroids_3d.append({
                "cluster": cluster, "x": float(xyz[:, 0].mean()),
                "y": float(xyz[:, 1].mean()), "z": float(xyz[:, 2].mean())
            })

    topics = (evaluate_topic_coverage(X_valid, [chunk_ids[i] for i in valid_indices], expected_topics, embedding_model, similarity_threshold)
              if expected_topics else None)

    full_labels = np.full(len(texts), -1, dtype=int)
    full_labels[valid_indices] = labels

    def cluster_label(c):
        label_terms = ", ".join(terms[c][:3])
        return f"C{c + 1}" + (f": {label_terms}" if label_terms else "")

    return {
        "summary": {
            "k": selected_k, "k_auto": best_k, "auto": auto_k, "threshold": float(t),
            "n_analyzed": n_analyzed, "silhouette": silhouette, "balance": balance,
            "n_under": sum(r["status"] == "sottorappresentata" for r in cluster_rows),
            "n_single_doc": sum(r["single_doc"] for r in cluster_rows),
            "mean_density": float(np.mean([r["density"] for r in cluster_rows])) if cluster_rows else 0.0,
            "cp_kb_topics": topics["cp_kb"] if topics else None
        },
        "areas": cluster_rows,
        "under": [r for r in cluster_rows if r["status"] == "sottorappresentata"],
        "topics": topics,
        "labels": full_labels,
        "plot": {
            "names": [cluster_label(c) for c in range(selected_k)], "centroids": centroids_3d,
            "sizes": [int(s) for s in sizes], "uniform": n_analyzed / selected_k,
            "scan": k_scan, "k": selected_k,
            "heat": {
                "docs": [doc_names[d] for d in top_docs], "z": heatmap
            }
        }
    }

