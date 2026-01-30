import os
from dotenv import load_dotenv

from raglib_faiss import RagSettings, RagEngineFaiss

STATE_PATH = "rag_state.json"
INDEX_PATH = "rag_index.faiss"
CHUNKS_PATH = "rag_chunks.jsonl"

def main():
    load_dotenv()

    docs_dir = os.environ.get("DOCS_DIR", "./documents")

    settings = RagSettings(
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5"),
        chunk_tokens=int(os.getenv("CHUNK_TOKENS", "450")),
        overlap_tokens=int(os.getenv("OVERLAP_TOKENS", "80")),
        initial_retrieve_k=int(os.getenv("INITIAL_RETRIEVE_K", "120")),
        final_context_chunks=int(os.getenv("FINAL_CONTEXT_CHUNKS", "12")),
        per_company_soft_cap=int(os.getenv("PER_COMPANY_SOFT_CAP", "1")),
        allow_extra_if_margin=float(os.getenv("ALLOW_EXTRA_IF_MARGIN", "0.04")),
        allow_extra_if_ratio=float(os.getenv("ALLOW_EXTRA_IF_RATIO", "1.08")),
    )

    rag = RagEngineFaiss(settings)
    stats = rag.train_from_folder(docs_dir)

    extra = {
        "docs_dir": os.path.abspath(docs_dir),
        "documents": stats["documents"],
        "chunks": stats["chunks"],
        "dim": stats["dim"],
    }

    rag.save(STATE_PATH, INDEX_PATH, CHUNKS_PATH, extra)

    print("\nDone.")
    print(f"Docs folder: {extra['docs_dir']}")
    print(f"Indexed {extra['documents']} PDFs into {extra['chunks']} chunks. dim={extra['dim']}")
    print(f"Saved: {STATE_PATH}, {INDEX_PATH}, {CHUNKS_PATH}")

if __name__ == "__main__":
    main()
