import numpy as np
import statistics
import logging
import pypdf
import json
import time
import re
from sentence_transformers import SentenceTransformer
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATASET = "./dataset"                   # Dataset: *.pdf
EMBEDDING = "sentence-transformers/all-mpnet-base-v2"   # Modello di embedding
MODE = "semantic"                       # Tipologia di chunking: fixed / recursive / semantic
CHUNK_SIZE = 500                        # Dimensione chunk
CHUNK_OVERLAP = 50                      # Sovrapposizione
MIN_SEMANTIC_SIZE = 150
SEMANTIC_PERCENTILE = 25
PREVIEW = 3
OUTPUT = f"output/chunks_{MODE}.jsonl"  # File di output

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class ChunkingConfig:
    mode: str = MODE
    size: int = CHUNK_SIZE
    overlap: int = CHUNK_OVERLAP
    min_size: int = MIN_SEMANTIC_SIZE
    sem_percentile: int = SEMANTIC_PERCENTILE
    embedding_model: str = EMBEDDING
    batch_size: int = 32
    
    def __post_init__(self):
        if self.mode not in {"fixed", "recursive", "semantic"}:
            raise ValueError("mode - valori ammessibili: fixed, recursive, semantic.")
        if self.size <= 0:
            raise ValueError("size - valori ammissibili: interi positivi.")
        if self.mode == "fixed" and not (0 <= self.overlap < self.size):
            raise ValueError(f"overlap - valori ammissibili: interi compresi tra 0 e {self.size} - 1 (size-1).")

def trimming_space(text: str, start, end) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end

'''
    Strategia A) Chunking Fisso
'''

def fixed_chunking(text: str, chunk_size = CHUNK_SIZE, chunk_overlap = CHUNK_OVERLAP) -> list[tuple[int, int]]:
    spans = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            search_text = start + chunk_size // 2
            split = max(text.rfind(" ", search_text, end), text.rfind("\n", search_text, end))
            if split > start:
                end = split
        spans.append((start, end))
        if end == len(text):
            break
        start = max(end - chunk_overlap, start + 1)
    return spans

'''
    Strategia B) Chunking Ricorsivo
'''

def recursive_chunking(text: str, chunk_size = CHUNK_SIZE, separators = ("\n\n", "\n", ". ", " ")) -> list[tuple[int, int]]:
    def splits(start, end, level):
        if start >= end:
            return []
        if end - start <= chunk_size:
            return [(start, end)]
        if level >= len(separators):
            return [(i, min(i + chunk_size, end)) for i in range(start, end, chunk_size)]

        separator = separators[level]
        pieces = []
        pos = start
        while pos < end:
            found = text.find(separator, pos, end)
            if found == -1:
                pieces.append((pos, end))
                break
            piece_end = found + len(separator)
            pieces.append((pos, piece_end))
            pos = piece_end

        output = []
        current = None
        for p_start, p_end in pieces:
            if p_end - p_start > chunk_size:
                if current:
                    output.append(current); current = None
                output.extend(splits(p_start, p_end, level+1))
                continue
            if not current:
                current = (p_start, p_end)
            elif p_end - current[0] <= chunk_size:
                current = (current[0], p_end)
            else:
                output.append(current)
                current = (p_start, p_end)
        if current:
            output.append(current)
        return output
    return splits(0, len(text), 0)

'''
    Strategia C) Chunking Semantico
'''
@lru_cache(maxsize=2)
def get_embedder(model_name):
    return SentenceTransformer(model_name)

def encode_texts(texts, embedding_model = EMBEDDING, batch_size = 32) -> np.asarray:
    if not texts:
        return np.empty((0, 0))
    model = get_embedder(embedding_model)
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True, 
                              convert_to_numpy=True, normalize_embeddings=True)
    return np.asarray(embeddings, dtype=np.float32)

def split_into_sentences(text: str, max_chunk_size=CHUNK_SIZE) -> list[tuple[int, int]]:
    units, start = [], 0
    for match in re.finditer(r"(?<=[.!?])\s+|\n\s*\n", text):
        if match.start() > start:
            units.append((start, match.start()))
        start = match.end()
    if start < len(text):
        units.append((start, len(text)))

    output = []
    for start, end in units:
        if end - start > max_chunk_size:
            output.extend((start + a, start + b) for a, b in recursive_chunking(text[start:end], max_chunk_size))
        else: 
            output.append((start, end))
    return [(s, e) for s, e in output if text[s:e].strip()]

def semantic_chunking(text: str, config: ChunkingConfig) -> list[tuple[int, int]]:
    units = split_into_sentences(text, config.size)
    if len(units) < 2:
        return units

    embeddings = encode_texts([text[s:e] for s,e in units], config.embedding_model, config.batch_size)
    similarities = np.clip(np.sum(embeddings[:-1] * embeddings[1:], axis=1), -1.0, 1.0)
    cutoff = float(np.percentile(similarities, config.sem_percentile))

    spans = []
    current_start, current_end = units[0]
    for idx, (start, end) in enumerate(units[1:], start=1):
        too_big = end - current_start > config.size
        topic_shift = (similarities[idx - 1] < cutoff) and (current_end - current_start >= config.min_size)
        
        if too_big or topic_shift:
            spans.append((current_start, current_end)); current_start = start
        current_end = end

    spans.append((current_start, current_end))
    return spans

''' Useful functions '''

def split_text(text: str, config: ChunkingConfig) -> list[tuple[int, int]]:
    if not text.strip():
        return []
    if config.mode == "fixed":
        return fixed_chunking(text, config.size, config.overlap)
    elif config.mode == "recursive": 
        return recursive_chunking(text, config.size)
    return semantic_chunking(text, config)

def discover_pdf_files(directory) -> tuple[Path, list[Path]]:
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"directory non valida: {root}.")
    files = sorted(p for p in root.glob("*") if p.is_file() and p.suffix.lower() == ".pdf")
    if not files:
        raise FileNotFoundError(f"nessun file trovato: {root}.")
    return root, files

def extract_pdf_content(file_path) -> tuple[str, list[dict[str, int]]]:
    pieces, pages = [], []
    offset = 0
    with Path(file_path).open("rb") as fp:
        reader = pypdf.PdfReader(fp)
        for num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if not text.strip():
                continue
            if pieces:
                offset += 2
            start = offset
            pieces.append(text)
            offset += len(text)
            pages.append({"page": num, "start": start, "end": offset})
    return "\n\n".join(pieces), pages

def create_chunks4files(root: Path, files: list[Path], config: ChunkingConfig):
    chunks = []
    report = {
        "documents_found": len(files), "documents_processed": 0,
        "documents_empty": 0, "documents_failed": 0, "errors": []
    }

    for file in files:
        doc_id = file.relative_to(root).as_posix()
        try:
            text, pages = extract_pdf_content(file)
        except Exception as e:
            report["documents_failed"] += 1
            report["errors"].append({"doc_id": doc_id, "error": f"{type(e).__name__}: {e}"})
            logger.warning("errore in lettura - %s: %s", doc_id, e)
            continue

        if not text.strip():
            report["documents_empty"] += 1; continue

        spans = split_text(text, config)
        for chunk_idx, (start, end) in enumerate(spans):
            start, end = trimming_space(text, start, end)
            if start == end:
                continue

            source_pages = [p["page"] for p in pages if p["start"] < end and p["end"] > start]
            chunk = {
                "chunk_id": f"{doc_id}::{chunk_idx:04d}",
                "doc_id": doc_id, 
                "start": start, "end": end, 
                "text": text[start:end], "pages": source_pages,
                "chunker": config.mode, "chunk_size": config.size, "source_format": "pdf"
            }
            if config.mode == "fixed":
                chunk["overlap"] = config.overlap
            elif config.mode == "semantic":
                chunk.update({
                    "min_size": config.min_size,
                    "sem_percentile": config.sem_percentile,
                    "embed_model": config.embedding_model
                })
            chunks.append(chunk)
        report["documents_processed"] += 1
    return chunks, report

def save_chunks_to_json(chunks, output) -> Path:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for chunk in chunks:
            fp.write(json.dumps(chunk, ensure_ascii=True) + "\n")
    return path

def run_chunking_pipeline(directory=DATASET, config: ChunkingConfig=None, output=OUTPUT):
    config = config or ChunkingConfig
    started = time.perf_counter()

    root, files = discover_pdf_files(directory)
    chunks, report = create_chunks4files(root, files, config)
    lengths = [len(c["text"]) for c in chunks]

    report.update({
        "mode": config.mode,
        "chunk_size": config.size,
        "n_chunks": len(chunks),
        "lengths": {
            "min": min(lengths, default=0), "median": float(statistics.median(lengths)) if lengths else 0.0,
            "max": max(lengths, default=0)
        }
    })
    output = save_chunks_to_json(chunks, output) if output else None
    report["output"] = str(output) if output else None
    report["seconds"] = round(time.perf_counter() - started, 2)
    return {"chunks": chunks, "report": report}

def main():
    logging.basicConfig(level=logging.INFO, format="[[%(levelname)s] %(message)s]")
    config = ChunkingConfig()
    output = OUTPUT or f"output/chunks_{config.mode}.jsnol"
    results = run_chunking_pipeline(DATASET, config, output)

    print(f"\n--- Statistiche ---\n"
          f"{json.dumps(results['report'], indent=2, ensure_ascii=False)}\n")
    if PREVIEW > 0:
        print(f"--- Preview ---")
        for chunk in results["chunks"][:PREVIEW]:
            print(f"\n-- {chunk['chunk_id']} ({len(chunk['text'])} caratteri; pagine {chunk['pages']})\n"
                  f"{chunk['text'][:300]}")

if __name__ == "__main__":
    main()

