import numpy as np
from utils import content_chars, words, numbers, position

'''
    Ridondanza e Coerenza informativa
    - Ridondanza = |chunk in gruppi di quasi duplicati| / totale
    - C = |coppie contradditorie| / totale giudicate
    - C' = |chunk in almeno una coppia contradditoria| / totale
    - Coerenza = 1 - C 
'''

def prepare_chunks(chunks, min_chars=40):
    texts = [chunk["text"] for chunk in chunks]
    ids = [chunk["chunk_id"] for chunk in chunks]
    n = len(chunks)
    doc_names = sorted({chunk["doc_id"] for chunk in chunks})
    doc_to_index = {name: i for i, name in enumerate(doc_names)}

    docs = np.array([doc_to_index[chunk["doc_id"]] for chunk in chunks], dtype=np.int32)
    positions = np.array([position(chunk["chunk_id"]) for chunk in chunks], dtype=np.int32)
    fragments = np.array([content_chars(text) < min_chars for text in texts], dtype=bool)

    return {
        "texts": texts, "ids": ids, "n": n,
        "doc_names": doc_names, "docs": docs,
        "positions": positions, "fragments": fragments,
        "n_effective": int((~fragments).sum()),
        "min_chars": min_chars
    }

'''
    Coppie (i<j) con sim > min_sim
    - non valido: stesso chunk, chunk adiacenti dello stesso documento o se uno dei due è un frammento
    - calcolo a blocchi: O(block * n) invece di O(n*n)
    - return: (I, J, S, nearest), nearest[i]: sim con il vicino più simile tra le coppie valide
'''
def find_similar_pairs(embedding, data, min_sim, block_size = None):
    n = len(embedding)
    nearest = np.full(n, -1.0, dtype=np.float32)
    if n == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float32), nearest

    docs, pos, frag = data["docs"], data["positions"], data["fragments"]
    block = block_size or max(32, min(2048, int(5e7 // max(n, 1))))
    cols = np.arange(n)[None, :]
    parts_i, parts_j, parts_s = [], [], []

    for start in range(0, n, block):
        stop = min(start + block, n)
        rows = np.arange(start, stop)[:, None]
        sim = embedding[start:stop] @ embedding.T
        invalid = ((cols == rows) | ((docs[rows] == docs[cols]) & (np.abs(pos[rows] - pos[cols]) == 1)) | frag[rows] | frag[cols])
        sim[invalid] = -1.0
        nearest[start:stop] = sim.max(axis=1)
        r, c = np.nonzero((sim >= min_sim) & (cols > rows))
        parts_i.append(r + start)
        parts_j.append(c)
        parts_s.append(sim[r, c])

    if not parts_i:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float32), nearest
    return (np.concatenate(parts_i), np.concatenate(parts_j), np.concatenate(parts_s).astype(np.float32), nearest)

'''
    - return: True, se i due chunk contengono gli stessi numeri
    - coppie con numeri diversi non vengono trattate come duplicati, sono candidate a contraddizione
'''
def numeric_guard_mask(texts, left_indices, right_indices):
    cache = {}
    def nums(i):
        if i not in cache:
            cache[i] = numbers(texts[i])
        return cache[i]

    return np.fromiter((nums(i) == nums(j) for i, j in zip(left_indices.tolist(), right_indices.tolist())), dtype=bool, count=len(left_indices))

'''
    Dimensione 2) Ridondanza
    - componenti connesse con almeno 2 nodi = gruppi di quasi-duplicati
'''
def find_duplicate_groups(n, similatity_edges):
    n = int(n)
    parent = list(range(n))
    size = [1] * n

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in similatity_edges:
        i, j = int(i), int(j)
        if not (0 <= i < n and 0 <= j < n):
            raise IndexError(f"Arco fuori intervallo, n={n}: {(i, j)}")
        root_a, root_b = find(i), find(j)
        if root_a == root_b:
            continue
        if size[root_a] < size[root_b]:
            root_a, root_b = root_b, root_a
        parent[root_b] = root_a
        size[root_a] += size[root_b]

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [g for g in sorted(groups.values(), key=lambda g: g[0]) if len(g) > 1]

def compute_redundancy(threshold, left_indices, right_indices, similarities, docs, total_chunks, effective_chunks = None):
    effective_chunks = effective_chunks if effective_chunks is not None else total_chunks
    keep = similarities >= threshold
    kept_i, kept_j = left_indices[keep], right_indices[keep]
    edges = list(zip(kept_i.tolist(), kept_j.tolist()))
    groups = find_duplicate_groups(total_chunks, edges)
    sizes = [len(g) for g in groups]

    excess = sum(s - 1 for s in sizes)
    cross_doc = int(np.sum(docs[kept_i] != docs[kept_j])) if len(kept_i) else 0

    metrics = {
        "threshold": float(threshold),
        "redundant_chunks": sum(sizes),
        "redundant_chunk_share": sum(sizes) / effective_chunks if effective_chunks else 0.0,  # = R
        "n_groups": len(groups),
        "max_group_size": max(sizes, default=0),
        "mean_group_size": float(np.mean(sizes)) if sizes else 0.0,
        "excess_units": excess,
        "redundancy_rate": excess / effective_chunks if effective_chunks else 0.0,  # quota di chunk eliminabili
        "pairs_cross_doc": cross_doc,
        "pairs_same_doc": len(edges) - cross_doc
    }
    return metrics, groups, edges

def sweep_redundancy_thresholds(thresholds, left_indices, right_indices, similarities, docs, total_chunks, effective_chunks=None):
    return [compute_redundancy(t, left_indices, right_indices, similarities, docs, total_chunks, effective_chunks)[0] for t in thresholds]

'''
    Dimensione 3) Coerenza informativa
    - coppie candidate: sim(i, j) >= t e testo non identico. Ordinate per priorità di giudizio
'''
def select_contradiction_candidates(texts, chunk_ids, docs, left_indices, right_indices, similarities, candidate_threshold=0.85):
    words_cache = {}
    nums_cache = {}

    def get_words(idx):
        if idx not in words_cache:
            words_cache[idx] = words(texts[idx])
        return words_cache[idx]

    def get_nums(idx):
        if idx not in nums_cache:
            nums_cache[idx] = numbers(texts[idx])
        return nums_cache[idx]

    candidates = []
    for k in np.where(similarities >= candidate_threshold)[0]:
        i, j = int(left_indices[k]), int(right_indices[k])
        if get_words(i) == get_words(j):
            continue
        numbers_i, numbers_j = get_nums(i), get_nums(j)
        candidates.append({
            "i": i, "j": j, "a": chunk_ids[i], "b": chunk_ids[j],
            "sim": float(similarities[k]),
            "cross_doc": bool(docs[i] != docs[j]),
            "numeric_diff": bool(numbers_i and numbers_j and numbers_i != numbers_j)
        })
    candidates.sort(key=lambda p: (-p["cross_doc"], -p["numeric_diff"], -p["sim"]))
    return candidates


def summarize_contradiction_candidates(candidates):
    return {
        "candidate_pairs": len(candidates),
        "candidate_numeric_diff": sum(p["numeric_diff"] for p in candidates),
        "candidates_cross_doc": sum(p["cross_doc"] for p in candidates),
    }

def compute_coherence(judged_pairs, effective_chunks, total_candidates=None):
    valid = [p for p in judged_pairs if p.get("relation") not in (None, "invalid")]
    contradictions = [p for p in valid if p["relation"] == "contraddizione"]
    chunks_in_contradiction = {p["i"] for p in contradictions} | {p["j"] for p in contradictions}

    c_pairs = len(contradictions) / len(valid) if valid else None
    c_chunks = len(chunks_in_contradiction) / effective_chunks if effective_chunks else None

    out = {
        "n_judged": len(valid),
        "n_invalid": len(judged_pairs) - len(valid),
        "n_contradictions": len(contradictions),
        "n_chunks_in_contradiction": len(chunks_in_contradiction),
        "C_pairs": c_pairs,
        "C_chunks": c_chunks,
        "coerenza": None if c_pairs is None else 1 - c_pairs,
        "coerenza_chunks": None if c_chunks is None else 1 - c_chunks
    }
    if total_candidates is not None:
        out["n_candidates"] = total_candidates
        # Se minore di 1, C è calcolato solo su un sottoinsieme (i candidati più prioritari)
        out["judged_share"] = len(valid) / total_candidates if total_candidates else None
    return out

