import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from sklearn.decomposition import PCA

matplotlib.use("Agg")

def principal_component_analysis(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X deve essere una matrice bidimensionale.")

    n_samples, n_features = X.shape 
    if n_samples == 0 or n_features == 0:
        raise ValueError(f"PCA impossibile perché mancano samples o features.")
    if not np.isfinite(X).all():
        raise ValueError(f"X presenta valori NaN o infiniti.")
    
    if n_samples < 2:
        return np.zeros((n_samples, 3)), np.zeros(3)

    k = min(3, n_samples, n_features)
    pca = PCA(n_components=k)
    transformed = pca.fit_transform(X)

    component = np.pad(transformed, ((0, 0), (0, 3 - k)))
    variance = np.pad(pca.explained_variance_ratio_, (0, 3 - k))
    return component, variance

def _build_segments(C, pairs, n):
    valid = [(i, j) for i, j in pairs if 0 <= i < n and 0 <= j < n]
    if not valid:
        return np.empty((0, 2, 3))

    idx = np.asarray(valid, dtype=int)
    return np.stack([C[idx[:, 0]], C[idx[:, 1]]], axis=1)

def plot_three_dimensions(C, var, docs, redundancy_groups, redundancy_edges, candidate_pairs, threshold, path, show = False, frag_mask = None):
    C, var = np.asarray(C, dtype=float), np.asarray(var, dtype=float)
    docs = list(docs)

    if C.ndim != 2 or C.shape[1] != 3:
        raise ValueError(f"C deve avere shape: (num_chunk, 3).")
    n = len(C)
    if len(docs) != n:
        raise ValueError(f"docs deve avere un elemento per chunk.")
    if var.ndim != 1 or len(var) < 3:
        raise ValueError(f"var deve avere almeno 3 valori.")
    if not np.isfinite(C).all() or not np.isfinite(var[:3]).all():
        raise ValueError(f"C e var[:3] non devono avere NaN o valori infiniti.")

    cmap = matplotlib.colormaps["tab20"]
    doc_keys = list(dict.fromkeys(docs))
    doc_colors = {
        key: cmap(i % cmap.N) for i, key in enumerate(doc_keys)
    }
    colors = np.array([doc_colors[doc] for doc in docs])

    in_group = np.zeros(n, dtype=bool)
    for group in redundancy_groups:
        indices = np.asarray(group, dtype=int)
        if indices.size and np.any((indices < 0) | (indices >= n)):
            raise IndexError(f"Un gruppo ridondante ha indice fuori range.")
        in_group[indices] = True

    if frag_mask is None:
        frag = np.zeros(n, dtype=bool)
    else:
        frag = np.asarray(frag_mask, dtype=bool)
        if frag.shape != (n,):
            raise ValueError("frag_mask deve avere un valore per ogni chunk.")

    in_group &= ~frag
    plain = ~(in_group | frag)
    fig = plt.figure(figsize=(11, 8.5))

    try:
        ax = fig.add_subplot(111, projection="3d")

        if plain.any():
            ax.scatter(C[plain, 0], C[plain, 1], C[plain, 2], c=colors[plain], s=28, alpha=0.75)

        if in_group.any():
            ax.scatter(C[in_group, 0], C[in_group, 1], C[in_group, 2], c=colors[in_group], s=90, edgecolors="black", linewidths=1.4, alpha=0.95)

        if frag.any():
            ax.scatter(C[frag, 0], C[frag, 1], C[frag, 2], c="gray", marker="x", s=35, alpha=0.8)

        # Archi ridondanti
        red_segments = _build_segments(C, list(redundancy_edges)[:300], n)
        if len(red_segments):
            ax.add_collection3d(Line3DCollection(red_segments, colors="black", alpha=0.35, linewidths=1))

        # Contraddizioni
        contradictions, candidates = [], []
        for pair in candidate_pairs:
            i, j = pair.get("i"), pair.get("j")
            if isinstance(i, (int, np.integer)) and isinstance(j, (int, np.integer)):
                if pair.get("relation") == "contraddizione":
                    contradictions.append((i, j))
                else: 
                    candidates.append((i, j))

        candidate_segments = _build_segments(C, candidates[:200], n)
        if len(candidate_segments):
            ax.add_collection3d(Line3DCollection(candidate_segments, colors="orange", alpha=0.45, linewidhts=1, linestyles="--"))

        contradiction_segments = _build_segments(C, contradictions, n)
        if len(contradiction_segments):
            ax.add_collection3d(Line3DCollection(contradiction_segments, colors="red", alpha=0.9, linewidths=2.4, linestyles="-"))
        
        ax.set_xlabel(f"PC1 ({var[0]:.1%})")
        ax.set_ylabel(f"PC2 ({var[1]:.1%})")
        ax.set_zlabel(f"PC3 ({var[2]:.1%})")
        ax.set_title(f"Spazio latente dei chunk (PCA 3D, varianza: {var[:3].sum():.1%})\n"
                     f"Gruppi di chunk quasi-duplicati: cos >= {threshold:.2f}")
        handles = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor="gray", markeredgecolor="black", markersize=9, label="Gruppo quasi-duplicati"),
            Line2D([0], [0], marker="x", color="gray", linestyle="", markersize=7, label="Frammanti pdf esclusi"),
            Line2D([0], [0], color="orange", linestyle="--", label="Coppie candidate"),
            Line2D([0], [0], color="red", linewidth=2.4, label="Contraddizioni etichettate"),
        ]
        if len(doc_keys) <= 12:
            handles.extend(
                Line2D([0], [0], marker="o", color="w", markerfacecolor=doc_colors[key], markersize=8, label=str(key)[:28]) for key in doc_keys
            )
        ax.legend(handles=handles, loc="upper left", fontsize=7)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
    finally:
        plt.close(fig)


def plot_histogram(near_similarities, duplicate_threshold, candidate_threshold, path, show = False):
    near_similarities = np.asarray(near_similarities, dtype=float).ravel()

    if not np.isfinite(near_similarities).all():
        raise ValueError(f"near_similarities contiene Nan o valori infiniti.")
    if not np.isfinite(near_similarities) or not np.isfinite(candidate_threshold):
        raise ValueError(f"threshold: deve essere un numero finito.")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    try:
        if len(near_similarities):
            ax.hist(near_similarities, bins=40, color="steelblue", edgecolor="white")
        else:
            ax.text(0.5, 0.5, "Nessun dato disponibile", transform=ax.transAxes, ha="center", va="center")

        ax.axvline(duplicate_threshold, color="black", linestyle="-", label=f"soglia quasi-duplicati ({duplicate_threshold:.2f})")
        ax.axvline(candidate_threshold, color="orange", linestyle="--", label=f"soglia candidati ({candidate_threshold:.2f})")
        ax.set_xlabel("Cosine similarity con il chunk vicino più simile (esclusi chunk adiacenti e frammenti)")
        ax.set_ylabel("Numeri di chunk")
        ax.legend()
        ax.set_title("Calibrazione delle soglie nello spazio latente")

        fig.tight_layout()
        fig.savefig(path, dpi=150)
        if show:
            plt.show()
    finally:
        plt.close(fig)


