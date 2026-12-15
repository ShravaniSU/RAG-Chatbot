import os
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

DOCS_DIR = Path("docs")
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
GROQ_MODEL = "openai/gpt-oss-20b"


def load_chunks(docs_dir: Path) -> list[dict]:
    chunks = []
    for file_path in sorted(docs_dir.glob("*.md")):
        text = file_path.read_text(encoding="utf-8")
        # Split on markdown sections so each topic section is retrieved cleanly
        sections = [s.strip() for s in text.split("\n## ") if s.strip()]
        for section in sections:
            formatted = section if section.startswith("#") else f"## {section}"
            chunks.append({"source": file_path.name, "text": formatted})
    return chunks


def build_index(chunks: list[dict], embedder: SentenceTransformer) -> np.ndarray:
    texts = [c["text"] for c in chunks]
    return embedder.encode(texts, normalize_embeddings=True)


def retrieve(
    query: str,
    chunks: list[dict],
    embeddings: np.ndarray,
    embedder: SentenceTransformer,
    top_k: int = 2,
) -> list[dict]:
    query_vec = embedder.encode([query], normalize_embeddings=True)[0]
    scores = embeddings @ query_vec
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in top_indices]


def ask_groq(client: Groq, question: str, retrieved_chunks: list[dict]) -> str:
    context = "\n\n---\n\n".join(
        f"[{c['source']}]\n{c['text']}" for c in retrieved_chunks
    )
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the user's question using ONLY the provided context. "
                    "Cite the source filename in brackets (e.g., [llmops.md]). "
                    "If the answer is not in the context, say you don't have that information."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ],
    )
    return response.choices[0].message.content


def main():
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("Missing GROQ_API_KEY in .env")

    print("Loading embedding model and indexing docs...")
    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    chunks = load_chunks(DOCS_DIR)
    embeddings = build_index(chunks, embedder)
    client = Groq()

    print(f"Indexed {len(chunks)} chunks. Ask a question (type 'exit' to quit).\n")
    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        matches = retrieve(question, chunks, embeddings, embedder, top_k=2)
        answer = ask_groq(client, question, matches)
        sources = ", ".join(sorted({m["source"] for m in matches}))
        print(f"\nBot ({sources}):\n{answer}\n")


if __name__ == "__main__":
    main()