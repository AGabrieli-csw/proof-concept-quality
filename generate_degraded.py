import copy
import json
import random
import re
from pathlib import Path

GROUND = Path("./output/chunks_semantic.jsonl")
OUTPUT_DIR = Path("./output")
SEED = 74

'''
    Utility read/write
'''
def load_file_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fp:
        return [json.loads(line) for line in fp if line.strip()]

def save_file_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for record in records:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"[success] è stato salvato in {path} ({len(records)} chunk).")

'''
    1) Copertura
    - rimozione di tutti i documenti della "flotta area"
'''
def make_low_coverage(chunks: list[dict]) -> list[dict]:
    to_removed = {
        "Airbus A350.pdf", "Airbus A380.pdf", "Boeing 787 Dreamliner.pdf"
    }
    degraded = [copy.deepcopy(chunk) for chunk in chunks if chunk["doc_id"] not in to_removed]
    removed = len(chunks) - len(degraded)
    print(f"[first step] copertura: rimossi {removed} chunk appartenti a {len(to_removed)} documenti.")
    return degraded

'''
    2) Ridondanza
    - duplicazione del 25% dei chunk valid (copie esatte e parafrasi)
'''
def make_high_redundancy(chunks: list[dict], ratio: float = 0.25) -> list[dict]:
    rng = random.Random(SEED)
    valid = [chunk for chunk in chunks if len(chunk["text"]) >= 60]
    k = max(1, int(len(valid) * ratio))
    selected = rng.sample(valid, k)

    degraded = [copy.deepcopy(chunk) for chunk in chunks]
    for idx, orig in enumerate(selected):
        dup = copy.deepcopy(orig)
        dup["chunk_id"] = f"{orig['doc_id']}::{9000 + idx:04d}"
        dup["chunker"] = "val_high_redundancy"
        if idx % 2 == 1:
            dup["text"] = dup["text"].replace("Overview", "Summary").replace("Policy", "Guideline")
        degraded.append(dup)

    expected_share = len(selected) / len(degraded)
    print(f"[second step] ridondanza: aggiunti {len(selected)} duplicati su {len(degraded)} totali (~{expected_share:1f} quota extra).")
    return degraded

'''
    3) Coerenza
    - aggiunta di contraddizioni numeriche, normative su documenti diversi
'''
def make_low_coherence(chunks: list[dict], num_conflicts: int = 20) -> list[dict]:
    rng = random.Random(SEED)
    numeric_candidates = [chunk for chunk in chunks
                          if len(chunk["text"]) >= 80 and re.search(r"\b\d+\b", chunk["text"])]
    selected = rng.sample(numeric_candidates, min(num_conflicts, len(numeric_candidates)))

    degraded = [copy.deepcopy(chunk) for chunk in chunks]
    def invert_numbers(match: re.Match) -> str:
        val = int(match.group(0))
        return str(val + 15 if val < 50 else max(1, val // 2))

    for idx, orig in enumerate(selected):
        contraddiction = copy.deepcopy(orig)
        conflict_doc = f"CloudWay24_Revision_{idx % 4 + 1}.pdf"
        contraddiction["doc_id"] = conflict_doc
        contraddiction["chunk_id"] = f"{conflict_doc}::{9500 + idx:04d}"
        contraddiction["chunker"] = "val_low_coherence"

        text = re.sub(r"\b\d+\b", invert_numbers, orig["text"], count=2)
        text = (text.replace("allowed", "strictly prohibited").replace("included", "not included")
                .replace("free of charge", "subject to an extra fee"))
        if text == orig["text"]:
            text = "IMPORTAT NOTICE: Contrary to standard rules, this service is NOT available. " + text
        contraddiction["text"] = text
        degraded.append(contraddiction)

    print(f"[third step] coerenza: aggiunte {len(selected)} coppie contradditorie cross-documento.")
    return degraded

'''
    4) Segmentazione
    - divisione del 30% dei chunk con frammenti troppo corti e frasi troncate
'''
def make_bad_segmentation(chunks: list[dict], ratio: float = 0.30) -> list[dict]:
    rng = random.Random(SEED)
    indices = set(rng.sample(range(len(chunks)), int(len(chunks) * ratio)))
    degraded = []

    for i, orig in enumerate(chunks):
        if i not in indices or len(orig["text"]) < 120:
            degraded.append(copy.deepcopy(orig))
            continue

        txt = orig["text"]
        cut_short = 35
        part1 = copy.deepcopy(orig)
        part1["chunk_id"] = f"{orig['doc_id']}::{i:04d}"
        part1["text"] = txt[:cut_short]
        part1["chunker"] = "val_bad_segmentation"

        part2 = copy.deepcopy(orig)
        part2["chunk_id"] = f"{orig['doc_id']}::{8000 + i:04d}"
        part2["text"] = txt[cut_short: cut_short + 140]
        part2["chunker"] = "val_bad_segmentation"

        degraded.extend([part1, part2])

    print(f"[foruth step] segmentazione: degradati {len(indices)} chunk in frammenti corti e troncati.")
    return degraded

def main():
    ground = load_file_jsonl(GROUND)
    print(f"[start] caricati {len(ground)} chunk base da {GROUND}.")

    save_file_jsonl(make_low_coverage(ground), OUTPUT_DIR / "chunks_val_coverage.jsonl")
    save_file_jsonl(make_high_redundancy(ground), OUTPUT_DIR / "chunks_val_redundancy.jsonl")
    save_file_jsonl(make_low_coherence(ground), OUTPUT_DIR / "chunks_val_coherence.jsonl")
    save_file_jsonl(make_bad_segmentation(ground), OUTPUT_DIR / "chunks_val_segmentation.jsonl")

if __name__ == "__main__":
    main()

