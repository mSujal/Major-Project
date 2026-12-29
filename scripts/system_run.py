"""
system_run.py: index a PDF (late chunking) and generate MCQs from it.

Usage:
    python system_run.py --pdf /path/to/book.pdf --num 3
    python system_run.py --pdf book.pdf --num 5 --topic "virtual memory"
    python system_run.py --pdf book.pdf --num 3 --fresh          # force re-index
    python system_run.py --pdf book.pdf --qna "What is a page table?"
"""
import os
import sys
import time
import argparse
import importlib
from pathlib import Path


def _find_project_root(start):
    for candidate in [start] + list(start.parents):
        if (candidate / "config.py").exists():
            return candidate
    return start


PROJECT_ROOT = _find_project_root(Path(__file__).resolve().parent)
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass

import config
from src.doc_processing.text_extraction import Extraction
from src.doc_processing.late_chunking import LateChunking
from src.doc_processing.vector_store import VectorStore


def _import_ragpipeline():
    candidates = [
        "src.doc_processing.ragpipeline",
        "src.ragpipeline",
    ]
    for mod in candidates:
        try:
            return importlib.import_module(mod).RAGPipeline
        except ModuleNotFoundError as e:
            if e.name and mod.startswith(e.name):
                continue
            raise
    raise ImportError("Could not locate ragpipeline.py; fix `candidates`.")


def _safe_reindex(lc, vs, rag, pdf_path):
    # Extract, chunk and embed BEFORE deleting the old index, then restore backup on failure.
    print("[run] Extracting text...")
    pages = Extraction(pdf_path).extract_text()
    print("[run] Chunking and embedding new index before replacing old...")
    chunk_embeddings = lc.run(pages)
    backup = vs.load_with_embeddings(pdf_path)
    print(f"[run] Backed up {len(backup[0])} existing chunk(s)")
    vs.delete(pdf_path)
    try:
        vs.store(pdf_path, lc.chunks, chunk_embeddings, lc.chunk_pages)
    except Exception:
        vs.delete(pdf_path)
        if backup and backup[0]:
            try:
                import torch
                backup_chunks, backup_pages, backup_embeddings = backup
                restore_embeddings = [torch.tensor(e) for e in backup_embeddings]
                vs.store(pdf_path, backup_chunks, restore_embeddings, backup_pages)
            except Exception as restore_exc:
                print(f"[run] WARNING: failed to restore previous index: {restore_exc}")
        raise
    rag.pdf_path = pdf_path
    rag.chunk_embeddings = chunk_embeddings


def main():
    parser = argparse.ArgumentParser(description="Index a PDF and generate MCQs.")
    parser.add_argument("--pdf", required=True, help="Path to the PDF file")
    parser.add_argument("--num", type=int, default=3, help="Number of MCQs (default 3)")
    parser.add_argument("--topic", default="all_topics",
                        help="Topic to search for (default: whole document)")
    parser.add_argument("--out", default="mcq_output", help="Output dir for MCQ JSON")
    parser.add_argument("--fresh", action="store_true",
                        help="Delete the existing index for this PDF and rebuild it")
    parser.add_argument("--qna", default=None,
                        help="Also ask a free-text question after indexing")
    args = parser.parse_args()

    pdf_path = str(Path(args.pdf).expanduser().resolve())
    if not os.path.isfile(pdf_path):
        sys.exit(f"PDF not found: {pdf_path}")

    api_key = (
        os.getenv("GROQ_API_KEY")
        or getattr(config, "GROQ_API_KEY", None)
        or getattr(config, "API_KEY", None)
    )
    if not api_key:
        print("[run] WARNING: no GROQ_API_KEY found; MCQ generation will fail.")

    RAGPipeline = _import_ragpipeline()
    t_all = time.perf_counter()

    print("[run] Loading model and vector store...")
    lc = LateChunking(model_name=config.MODEL, tokenizer_name=config.TOKENIZER)
    vs = VectorStore(persist_dir=config.PERSIST_DIR)
    rag = RAGPipeline(
        late_chunking=lc,
        api_key=api_key,
        vector_store=vs,
        mcq_store=None,
        # taxonomy_path=config.taxonomy_path_for(subject or None),
    )
    t0 = time.perf_counter()  
    if args.fresh and vs.is_indexed(pdf_path):  
        _safe_reindex(lc, vs, rag, pdf_path)  
    else:
        if vs.is_indexed(pdf_path):  
            pages = None            # index() loads chunks from the DB, so skip extraction
        else:  
            print("[run] Extracting text...")
            pages = Extraction(pdf_path).extract_text() 
        rag.index(pages, pdf_path)  
    print(f"[run] Index ready in {time.perf_counter() - t0:.1f}s")

    print(f"[run] Generating {args.num} MCQs (topic: {args.topic})...")
    t0 = time.perf_counter()
    result = rag.query_mcq(args.topic, pdf_path, num_questions=args.num,
                           save_json=True, output_dir=args.out)
    print(f"[run] MCQ generation took {time.perf_counter() - t0:.1f}s\n")

    print(result if result else
          "[run] No MCQs generated (relevance gate or LLM reported insufficient context).")

    if args.qna:
        print("\n[run] QnA:")
        answer = rag.query_qna(args.qna, pdf_path)
        print(answer if answer else "No relevant context found.")

    print(f"\n[run] Done in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
