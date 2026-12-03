import zipfile
from pathlib import Path

path = "rag-multi-corpus.zip"
target = "RAG-Multi-Corpus-main/datasets/CloudWay-24/pdf/"
output = "./dataset"

def extract_pdfs4zip(zip_path, output, target) -> list[Path]:
    zip_file = Path(zip_path)
    dest_dir = Path(output)
    dest_dir.mkdir(parents=True, exist_ok=True)

    extracted_files: list[Path] = []
    with zipfile.ZipFile(zip_file, "r") as archive:
        for member in archive.namelist():
            if member.startswith(target) and member.lower().endswith(".pdf"):
                filename = Path(member).name
                if filename:
                    target_path = dest_dir / filename
                    target_path.write_bytes(archive.read(member))
                    extracted_files.append(target_path)

    return extracted_files

print(f"Estratti {len(extract_pdfs4zip(path, output, target))} pdf in {output}.")

