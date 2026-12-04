import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import matplotlib.pyplot as plt
from judgement import UnavailableJudge, classify_chunk
from segmentation import compute_segmentation, finalize
from utils import OLLAMA_URL

def analyze_file(path: Path, label: str, args) -> dict:
    started = time.perf_counter()

    def progress(stage, done=None, total=None):
        suffix = f" {done}/{total}" if total else ""
        print(f"  [{label}] {stage}{suffix}", flush=True)

    judge_model = args.judge_model if args.judge_sample > 0 else None
    result, context = compute_segmentation(path, l_min=args.l_min, l_max=args.l_max, weights=(args.weight_length, args.weight_autonomy), judge=judge_model, 
                                           llm_sample=args.judge_sample, seed=args.seed, progress=progress)

    classified = []
    judge_error = None
    if judge_model:
        for number, index in enumerate(context["sample"], 1):
            chunk = context["chunks"][index]
            progress("classificazione llm", number, len(context["sample"]))
            try:
                category, reason = classify_chunk(chunk["text"], model=judge_model, url=args.ollama_url)
            except UnavailableJudge as uj:
                judge_error = str(uj)
                break
            
            classified.append({
                "index": index, "chunk_id": chunk["chunk_id"], "doc_id": chunk["doc_id"],
                "classe": category, "motivo": reason
            })

    finalize(result, context, classified, final=True)
    summary = result["summary"]
    truncation = result["truncation"]
    length_stats = result["lengths"]
    llm_stats = truncation["llm"]
    try:
        display_path = str(path.relative_to(ROOT))
    except ValueError:
        display_path = str(path)

    return {
        "label": label,
        "file": display_path,
        "summary": {
            "n_chunks": summary["n_chunks"],
            "n_documents": summary["n_documents"],
            "chunk_size": summary["chunk_size"],
            "sl": summary["gl"], 
            "st": summary["gt"],
            "st_source": summary["gt_source"],
            "s": summary["g"],
            "seconds": round(time.perf_counter() - started, 1)
        },
        "lengths": {
            "l_min": length_stats["l_min"], "l_max": length_stats["l_max"],
            "min": length_stats["min"], "max": length_stats["max"], "mean": length_stats["mean"], "median": length_stats["median"],
            "n_short": length_stats["n_short"], "n_long": length_stats["n_long"]
        },
        "truncation": {
            "heuristic_share": truncation["heuristic"]["gt_h"],
            "llm": {
                "planned": llm_stats["planned"],
                "n_classified": llm_stats["n_classified"], "n_valid": llm_stats["n_valid"], "n_invalid": llm_stats["n_invalid"],
                "counts": llm_stats["counts"],
                "gt": llm_stats["gt"], "ci": llm_stats["ci"]
            }
        },
        "classified": result["classified"],
        "judge_error": judge_error,
        "warnings": result["warnings"]
    }

def create_comparison_plot(results: list[dict], output_path: Path) -> None:
    labels = [result["label"] for result in results]
    metrics = (("S - Qualità complessiva", "s", "#2878a5"), ("Sl - Lunghezza", "sl", "#e39a32"),
               ("St - Autonomia", "st", "#c85b4a"))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), sharey=True)
    for axis, (title, key, color) in zip(axes, metrics):
        values = [result.get("summary", {}).get(key) for result in results]
        positions = list(range(len(labels)))
        present = [(position, value) for position, value in zip(positions, values) if value is not None]
        if present:
            axis.bar([position for position, _ in present], [value for _, value in present], color=color, width=0.58)
        for position, value in zip(positions, values):
            label = f"{value:.1%}" if value is not None else "N/D"
            axis.text(position, (value or 0) + 0.035, label, ha="center", va="bottom", fontsize=10)
        
        axis.set_title(title)
        axis.set_xticks(positions, labels, rotation=15, ha="right")
        axis.set_ylim(0, 1.12)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)

    axes[0].set_ylabel("Valore (0-100%)")
    fig.suptitle("Confronto qualità della segmentazione")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

LLM = "qwen2.5:7b-instruct"
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "output" / "chunks_semantic.jsonl")
    parser.add_argument("--validation", type=Path, default=ROOT / "output" / "chunks_val_segmentation.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output" / "segmentation_comparison")
    parser.add_argument("--judge-sample", type=int, default=30, help="Numero massimo di chunk classificati per file; 0 disattiva il campionamento LLM.")
    parser.add_argument("--judge-model", default=LLM, help="Modello Ollama; stringa vuota per usare solo le euristiche.")
    parser.add_argument("--ollama-url", default=OLLAMA_URL)
    parser.add_argument("--l-min", type=int, default=None, help="Lunghezza minima comune; omesso = valore automatico.")
    parser.add_argument("--l-max", type=int, default=None, help="Lunghezza massima comune; omesso = valore automatico.")
    parser.add_argument("--weight-length", type=float, default=0.5)
    parser.add_argument("--weight-autonomy", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0, help="Seed condiviso per rendere comparabili i campioni LLM.")
    return parser

def main() -> int:
    args = build_parser().parse_args()
    if args.judge_sample < 0:
        raise SystemExit("--judge-sample non può essere negativo.")

    files = (("semantic", args.baseline), ("val_segmentation", args.validation))
    missing = [str(path) for _, path in files if not path.is_file()]
    if missing:
        raise SystemExit("File di chunk mancanti:\n" + "\n".join(missing))

    results = []
    for label, path in files:
        print(f"\nAnalisi {label}: {path}", flush=True)
        try:
            results.append(analyze_file(path, label, args))
        except Exception as error:
            print(f"  ERRORE {label}: {type(error).__name__}: {error}", flush=True)
            results.append({
                "label": label, "file": str(path),
                "error": f"{type(error).__name__}: {error}"
            })

    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "segmentation_results.json"
    plot_path = output_dir / "segmentation_comparison.png"
    results_path.write_text(json.dumps({
        "settings": {
            "judge_sample_per_file": args.judge_sample if args.judge_model else 0,
            "judge_model": args.judge_model if args.judge_sample > 0 else None,
            "l_min": args.l_min,
            "l_max": args.l_max,
            "weights": {
                "length": args.weight_length, "autonomy": args.weight_autonomy
            },
            "seed": args.seed
        },
        "runs": results,
    }, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    
    create_comparison_plot(results, plot_path)
    print(f"\nRisultati: {results_path}"
          f"\nGrafico: {plot_path}")
    return 0 if all("error" not in result for result in results) else 1

if __name__ == "__main__":
    raise SystemExit(main())
