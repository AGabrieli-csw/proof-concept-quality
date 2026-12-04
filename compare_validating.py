import argparse
import json
import time
import sys
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import matplotlib.pyplot as plt

import judgement
from service import analyze_kb_metrics, apply_coherence_verdict
from utils import EMBEDDING, OLLAMA_URL

VALIDATION_FILES = (
    "chunks_val_coverage.jsonl", "chunks_val_redundancy.jsonl", "chunks_val_coherence.jsonl"
)

# Lettura di argomenti.txt
def parse_topics(path: Path) -> dict[str, list[str]]:
    topics: dict[str, list[str]] = {}

    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        if ":" not in line:
            raise ValueError(f"{path}, riga {line_number}: formato atteso 'Area: arg1; arg2'.")

        area, values = line.split(":", 1)
        items = [item.strip() for item in values.split(";") if item.strip()]
        if area.strip() and items:
            topics.setdefault(area.strip(), []).extend(items)
    if not topics:
        raise ValueError(f"non vi sono argomenti in {path}.")
    return topics

def analyze_file(path: Path, label: str, expected_topics: dict[str, list[str]], args) -> dict:
    started = time.perf_counter()

    def progress(stage, done = None, total = None):
        suffix = f" {done}/{total}" if total else ""
        print(f" [{label}] {stage}{suffix}", flush=True)

    result, context = analyze_kb_metrics(path, redundancy_threshold=args.redundancy_threshold, candidate_threshold=args.candidate_threshold,
                                         min_chunk_chars=args.min_chunk_chars, num_clusters=args.clusters, expected_topics=expected_topics,
                                         topic_threshold=args.topic_threshold, numeric_guard=True, max_judge_pairs=args.judge_pairs,
                                         embedding_model=args.embedding_model, progress_callback=progress)
    judged_pairs = []
    judge_error = None
    if args.judge_model and context["pairs_to_judge"]:
        pairs = context["pairs_to_judge"][:args.judge_pairs]
        for index, pair in enumerate(pairs, 1):
            progress("giudizio llm", index, len(pairs))
            try:
                relation, explanation = judgement.judge_pair(context["texts"][pair["i"]], context["texts"][pair["j"]],
                                                             model=args.judge_model, url=args.ollama_url)
            except judgement.UnavailableJudge as uj:
                judge_error = str(uj)
                break
            judged_pairs.append({
                **pair, "relation": relation, "explanation": explanation
            })
    if args.judge_model and not context["candidates"]:
        result["coerenza"].update(evaluated=True, C_pairs=0.0, C_chunks=0.0, coerenza=1.0, coerenza_chunks=1.0, n_judged=0, n_invalid=0, n_contradictions=0, 
                                  n_chunks_in_contradiction=0, n_candidates=0, judged_share=None)
    else:
        apply_coherence_verdict(result, context, judged_pairs, is_final=True)
    
    topics = result["copertura"].get("topics") or {}
    coherence = result["coerenza"]
    try:
        display_path = str(path.relative_to(ROOT))
    except ValueError:
        display_path = str(path)

    return {
        "label": label,
        "file": display_path,
        "summary": result["summary"],
        "coverage": {
            "cp_kb": topics.get("cp_kb"),
            "n_expected": topics.get("n_expected"),
            "n_covered": topics.get("n_covered"),
            "missing_topics": [item["topic"] for item in topics.get("missing", [])]
        },
        "redundancy": {
            "R": result["ridondanza"].get("R"),
            "metrics": result["ridondanza"].get("metrics", {})
        },
        "coherence": {
            key: coherence.get(key)
            for key in ("coerenza", "coerenza_chunks", "C_pairs", "C_chunks", "n_candidates", "n_judged", 
                        "n_invalid", "n_contradictions", "judged_share")
        },
        "judged_pairs": [{
            "a": pair["a"], "b": pair["b"], "similarity": pair["sim"],
            "relation": pair["relation"], "explanation": pair["explanation"]
            } for pair in judged_pairs
        ],
        "judge_error": judge_error,
        "warnings": result["warnings"],
        "seconds": round(time.perf_counter() - started, 1)
    }

def create_comparison_plot(results: list[dict], output_path: Path) -> None:
    labels = [result["label"] for result in results]
    metrics = (("Copertura attesa", "coverage", "cp_kb"), ("Quota ridondante", "redundancy", "R"),
               ("Coerenza (C)", "coherence", "coerenza"))
    colors = ("#2878a5", "#e39a32", "#568b68", "#c85b4a")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    for axis, (title, section, key) in zip(axes, metrics):
        values = [result.get(section, {}).get(key) for result in results]
        positions = list(range(len(labels)))
        available = [(position, value) for position, value in zip(positions, values) if value is not None]
        if available:
            axis.bar([position for position, _ in available], [value for _, value in available],
                     color=[colors[position % len(colors)] for position, _ in available], width=0.65)
        
        for position, value in zip(positions, values):
            axis.text(position, (value or 0) + (0.035 if value is not None else 0.02),
                      f"{value:.0%}" if value is not None else "N/D", ha="center", va="bottom", fontsize=9)
        
        axis.set_title(title)
        axis.set_xticks(positions, labels, rotation=25, ha="right")
        axis.set_ylim(0, 1.12)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    
    axes[0].set_ylabel("Valore (0-100%)")
    fig.suptitle("Confronto qualità dei chunk")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

LLM = "qwen2.5:7b-instruct"
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "output" / "chunks_semantic.jsonl")
    parser.add_argument("--validation-files", nargs="+", default=list(VALIDATION_FILES,), help="File validation in output/, indicati come nomi o percorsi.")
    parser.add_argument("--expected-topics", type=Path, default=ROOT / "attesi.txt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output" / "validation_comparison")
    parser.add_argument("--judge-pairs", type=int, default=30, help="Numero massimo di coppie candidate giudicate per dataset.")
    parser.add_argument("--judge-model", default=LLM, help="Modello Ollama; stringa vuota per saltare il giudizio LLM.")
    parser.add_argument("--ollama-url", default=OLLAMA_URL)
    parser.add_argument("--embedding-model", default=EMBEDDING)
    parser.add_argument("--redundancy-threshold", type=float, default=0.92)
    parser.add_argument("--candidate-threshold", type=float, default=0.85)
    parser.add_argument("--topic-threshold", type=float, default=0.55)
    parser.add_argument("--min-chunk-chars", type=int, default=40)
    parser.add_argument("--clusters", type=int, default=5, help="0 seleziona automaticamente il numero di cluster.")
    return parser

def main() -> int:
    args = build_parser().parse_args()
    if args.judge_pairs < 1:
        raise SystemExit(f"--judge-pairs deve essere almeno 1.")

    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    expected_topics = parse_topics(args.expected_topics)
    baseline = args.baseline if args.baseline.is_absolute() else ROOT / args.baseline
    files = [("semantic", baseline)]
    for value in args.validation_files:
        path = Path(value)
        if not path.is_absolute():
            path = ROOT / "output" / path
        files.append((path.stem.removeprefix("chunks_"), path))

    missing_files = [str(path) for _, path in files if not path.is_file()]
    if missing_files:
        raise SystemExit("File di chunk mancanti:\n" + "\n".join(missing_files))

    results = []
    for label, path in files:
        print(f"\nAnalisi {label}: {path}", flush=True)
        try:
            results.append(analyze_file(path, label, expected_topics, args))
        except Exception as error:
            print(f"  ERRORE {label}: {type(error).__name__}: {error}", flush=True)
            results.append({"label": label, "file": str(path), "error": f"{type(error).__name__}: {error}"})

    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "comparison_results.json"
    plot_path = output_dir / "comparison.png"
    results_path.write_text(json.dumps({
        "settings": {
            "expected_topics_file": str(args.expected_topics),
            "expected_topics": expected_topics,
            "judge_pairs_per_dataset": args.judge_pairs,
            "judge_model": args.judge_model or None,
            "embedding_model": args.embedding_model,
            "redundancy_threshold": args.redundancy_threshold,
            "candidate_threshold": args.candidate_threshold,
            "topic_threshold": args.topic_threshold,
        },
        "runs": results
    }, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    
    create_comparison_plot(results, plot_path)
    print(f"\nRisultati: {results_path}\n"
          f"Grafico: {plot_path}")
    return 0 if all("error" not in result for result in results) else 1

if __name__ == "__main__":
    raise(SystemExit(main()))