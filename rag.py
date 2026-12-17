from functools import lru_cache
from pathlib import Path
from typing import TypedDict

import lancedb


ROOT_DIR = Path(__file__).resolve().parent
PDF_DIR = ROOT_DIR / "data" / "pdfs"
DB_DIR = ROOT_DIR / "data" / "lancedb"
TABLE_NAME = "fashion_pdfs"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHAT_MODEL = "openai/gpt-4o-mini"
CHUNK_SIZE = 300
CHUNK_OVERLAP = 100
TOP_K = 4


class RetrievedChunk(TypedDict):
    text: str
    source: str
    page: int
    distance: float | None


@lru_cache(maxsize=1)
def get_embedding_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


def index_exists() -> bool:
    if not DB_DIR.exists():
        return False
    return TABLE_NAME in lancedb.connect(str(DB_DIR)).table_names()


def retrieve(question: str, top_k: int = TOP_K) -> list[RetrievedChunk]:
    if not question.strip():
        raise ValueError("Enter a question before searching the document index.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if not index_exists():
        raise RuntimeError("The PDF index is not built yet. Use Build / refresh index first.")

    vector = get_embedding_model().encode(
        [question],
        normalize_embeddings=True,
    )[0]
    matches = (
        lancedb.connect(str(DB_DIR))
        .open_table(TABLE_NAME)
        .search(vector.tolist())
        .limit(top_k)
        .to_list()
    )
    return [
        {
            "text": match["text"],
            "source": match["source"],
            "page": int(match["page"]),
            "distance": float(match["_distance"]) if match.get("_distance") is not None else None,
        }
        for match in matches
    ]


def generate_answer(question: str, matches: list[RetrievedChunk], api_key: str) -> str:
    if not api_key.strip():
        raise ValueError("Set OPENROUTER_API_KEY in Streamlit secrets or enter it in the sidebar.")
    if not matches:
        return "I couldn't find relevant information in the indexed PDFs to answer that question."

    from openai import OpenAI

    context = "\n\n".join(
        f"[{match['source']}, page {match['page']}]\n{match['text']}"
        for match in matches
    )
    response = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    ).chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a fashion-industry research assistant. Answer only "
                    "from the supplied document context. If it does not contain "
                    "the answer, say so. Cite supporting sources using the exact "
                    "filename and page number shown in the context. Do not invent "
                    "facts or citations."
                ),
            },
            {
                "role": "user",
                "content": f"Document context:\n{context}\n\nQuestion: {question}",
            },
        ],
    )
    answer = response.choices[0].message.content
    if not answer:
        raise RuntimeError("The chat model returned an empty answer.")
    return answer
