from dotenv import load_dotenv

from raglib_faiss import RagEngineFaiss, format_sources

STATE_PATH = "rag_state.json"
INDEX_PATH = "rag_index.faiss"
CHUNKS_PATH = "rag_chunks.jsonl"

def main():
    load_dotenv()

    rag = RagEngineFaiss.load(STATE_PATH, INDEX_PATH, CHUNKS_PATH)

    print("RAG-only mode (no LLM). Type 'exit' to quit.\n")

    while True:
        q = input("Question> ").strip()
        if not q or q.lower() in {"exit", "quit"}:
            break

        chunks = rag.retrieve(q)
        print("\nTop sources (context):\n")
        print(format_sources(chunks))
        print("\n")

if __name__ == "__main__":
    main()
