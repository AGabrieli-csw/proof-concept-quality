import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys
import json
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from pypdf import PdfReader
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PDF_DIR = BASE_DIR / "dataset"
CHUNKS_DIR = BASE_DIR / "output"
RESULTS_DIR = CHUNKS_DIR / "analysis"

MODES = ("fixed", "recursive", "semantic")
MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"

def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as fp:
        for line_number, line in enumerate(fp, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as je:
                raise ValueError(f"JSON non valido in {path.name}, riga {line_number}: {je}") from je
    return records

def summarize_pdf_corpus() -> pd.DataFrame:
    rows = []
    pdf_paths = sorted(PDF_DIR.glob("*.pdf"))

    for path in pdf_paths:
        try:
            reader = PdfReader(str(path))
            page_count = len(reader.pages)
            text_by_page = [(page.extract_text() or "").strip() for page in reader.pages]
 
            rows.append({
                "doc_id": path.name,
                "pages": page_count,
                "size_mb": path.stat().st_size / (1024 * 1024),
                "extracted_chars": sum(len(text) for text in text_by_page),
                "extracted_words": sum(len(text.split()) for text in text_by_page),
                "pages_without_text": sum(not text for text in text_by_page)
            })
        except Exception as e:
            print(f"[warning] PDF non leggibile {path.name}: {e}")

    return pd.DataFrame(rows)

def summarize_chunk_distributions(all_chunks: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    detail_rows = []
    for chunk in all_chunks:
        text = chunk.get("text") or ""
        detail_rows.append({
            "chunk_id": chunk.get("chunk_id", ""),
            "doc_id": chunk.get("doc_id", "documento_sconosciuto"),
            "mode": chunk.get("chunker", "modalita_sconosciuta"),
            "chars": len(text),
            "words": len(text.split()),
            "pages": ",".join(map(str, chunk.get("pages", [])))
        })

    details = pd.DataFrame(detail_rows)
    if details.empty:
        return details, pd.DataFrame()

    summary = (
        details.groupby("mode")
        .agg(chunks=("chunk_id", "count"), chars_mean=("chars", "mean"), chars_median=("chars", "median"), chars_std=("chars", "std"), chars_min=("chars", "min"), chars_max=("chars", "max"),
            chars_p95=("chars", lambda s: s.quantile(0.95)), words_mean=("words", "mean"), words_median=("words", "median"), words_std=("words", "std"), words_min=("words", "min"), 
            words_max=("words", "max"), words_p95=("words", lambda s: s.quantile(0.95))
        ).reset_index()
    )
    return details, summary

def plot_chunk_length_distribution(details: pd.DataFrame) -> None:
    if details.empty:
        return
    modes = [m for m in MODES if m in details["mode"].unique()]
    if not modes:
        return 
    data = [details.loc[details["mode"] == m, "words"].to_numpy() for m in modes]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot(data, tick_labels=modes, showfliers=True)
    ax.set_title("Distribuzione della lunghezza dei chunk")
    ax.set_ylabel("Numero di parole")
    ax.set_xlabel("Strategia di chunking")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "chunk_length_boxplot.png", dpi=180)
    plt.close(fig)

def plot_embedding_pca(all_chunks: list[dict]) -> None:
    texts = [(chunk.get("text") or "").strip() for chunk in all_chunks]
    valid_indices = [i for i, text in enumerate(texts) if text]
    if len(valid_indices) < 3:
        print("[info]] Meno di 4 chunk non vuoti: salto della PCA.")
        return

    valid_texts = [texts[i] for i in valid_indices]
    valid_chunks = [all_chunks[i] for i in valid_indices]

    print(f"[info] Calcolo embedding per {len(valid_texts)} chunk con {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(valid_texts, batch_size=32, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)

    pca = PCA(n_components=3, random_state=42)
    coordinates = pca.fit_transform(embeddings)

    projection = pd.DataFrame({
        "pc1": coordinates[:, 0],
        "pc2": coordinates[:, 1],
        "pc3": coordinates[:, 2],
        "doc_id": [c.get("doc_id", "documento_sconosciuto") for c in valid_chunks],
        "mode": [c.get("chunker", "modalita_sconosciuta") for c in valid_chunks],
        "chunk_id": [c.get("chunk_id", "") for c in valid_chunks],
    })
    projection.to_csv(RESULTS_DIR / "pca_coordinates.csv", index=False)

    variance = pca.explained_variance_ratio_
    total_var = variance[:3].sum() * 100
    axis_labels = [
        f"PC1 ({variance[0] * 100:.1f}% varianza)",
        f"PC2 ({variance[1] * 100:.1f}% varianza)",
        f"PC£ ({variance[2] * 100:.1f}% varianza)"
    ]

    # Vista 1: confronto delle strategie,
    fig, ax = plt.subplots(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    for mode in MODES:
        subset = projection[projection["mode"] == mode]
        if not subset.empty:
            ax.scatter(subset["pc1"], subset["pc2"], subset["pc3"], label=mode, alpha=0.65, s=28, depthshade=True)
    ax.set_title(f"Spazio latente dei chunk — colore per strategia ({total_var:.1f}% varianza)")
    ax.set_xlabel(axis_labels[0], labelpad=8)
    ax.set_ylabel(axis_labels[1], labelpad=8)
    ax.set_zlabel(axis_labels[2], labelpad=8)
    ax.legend(title="Strategia", loc="upper left")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "pca_by_strategy.png", dpi=180)
    plt.close(fig)

    # Vista 2: stessa proiezione, colorata per documento.
    docs = sorted(projection["doc_id"].unique())
    cmap = plt.get_cmap("gist_ncar", max(len(docs), 1))
    fig = plt.figure(figsize=(13, 9))
    ax = fig.add_subplot(111, projection="3d")
    for index, doc in enumerate(docs):
        subset = projection[projection["doc_id"] == doc]
        ax.scatter(subset["pc1"], subset["pc2"], subset["pc3"], label=doc, color=cmap(index), alpha=0.65, s=22, depthshade=True)
    ax.set_title(f"Spazio latente dei chunk — colore per documento ({total_var:.1f}% varianza)")
    ax.set_xlabel(axis_labels[0], labelpad=8)
    ax.set_ylabel(axis_labels[1], labelpad=8)
    ax.set_zlabel(axis_labels[2], labelpad=8)
    ax.legend(title="Documento", bbox_to_anchor=(1.04, 1), loc="upper left", fontsize=7, ncol=1)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "pca_by_document.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if not PDF_DIR.is_dir():
        sys.exit(f"Directory PDF non trovata: {PDF_DIR}")
    if not CHUNKS_DIR.is_dir():
        sys.exit(f"Directory JSONL non trovata: {CHUNKS_DIR}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Legge i tre file e verifica che il contenuto dichiari la strategia attesa.
    all_chunks = []
    for mode in MODES:
        path = CHUNKS_DIR / f"chunks_{mode}.jsonl"
        if not path.is_file():
            sys.exit(f"File mancante: {path}")

        chunks = load_jsonl(path)
        if not chunks:
            print(f"[warning] {path.name} è vuoto.")
        for chunk in chunks:
            chunk_mode = chunk.get("chunker", mode)
            if chunk_mode != mode:
                print(f"[warning] {path.name}: chunk {chunk.get('chunk_id')} dichiara chunker='{chunk_mode}'.")

            chunk["_analysis_mode"] = mode
            # Il nome del file è la fonte affidabile per il confronto tra strategie.
            chunk["chunker"] = mode
        print(f"[info] {path.name}: {len(chunks)} chunk")
        all_chunks.extend(chunks)

    pdfs = summarize_pdf_corpus()
    if not pdfs.empty:
        pdfs.to_csv(RESULTS_DIR / "pdf_inventory.csv", index=False)

    details, summary = summarize_chunk_distributions(all_chunks)
    details.to_csv(RESULTS_DIR / "chunk_details.csv", index=False)
    summary.to_csv(RESULTS_DIR / "chunk_summary.csv", index=False)

    if not details.empty:
        plot_chunk_length_distribution(details)
        plot_embedding_pca(all_chunks)

    print("\n--- Riepilogo pdf ---")
    if pdfs.empty:
        print("Nessun PDF trovato nella directory dataset.")
    else:
        print(f"PDF: {len(pdfs)} | pagine totali: {int(pdfs['pages'].sum())}\n"
              f"Dimensione totale: {pdfs['size_mb'].sum():.2f} MB\n"
              f"Pagine senza testo estratto: {int(pdfs['pages_without_text'].sum())}")

    print("\n--- Riepilogo chunk ---")
    if summary.empty:
        print("Nessun chunk trovato.")
    else:
        print(summary.round(2).to_string(index=False))

    print(f"\nRisultati salvati in: {RESULTS_DIR}")

if __name__ == "__main__":
    main()
