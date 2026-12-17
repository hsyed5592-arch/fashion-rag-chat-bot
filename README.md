# Fashion PDF RAG Chatbot

A Streamlit chat app that answers fashion-industry questions using passages retrieved from the PDFs in `data/pdfs/`. The RAG pipeline extracts page text, splits it into overlapping chunks, embeds and stores those chunks in a local LanceDB index, and sends relevant passages to an LLM for a grounded answer with filename and page citations.

## Project layout

```text
.
├── app.py                 # Streamlit chat interface
├── ingest.py              # PDF extraction, chunking, embedding, indexing
├── rag.py                 # Embeddings, retrieval, and OpenRouter chat
├── requirements.txt
├── data/
│   ├── pdfs/              # Source PDFs
│   └── lancedb/           # Generated local vector index
└── .streamlit/
    └── secrets.toml       # Optional local API key; do not commit
```

The included source documents are in `data/pdfs/`. Add or remove PDFs there and rebuild the index whenever the documents change.

## Models and dependencies

- **Chat LLM:** `openai/gpt-4o-mini` through OpenRouter's OpenAI-compatible API.
- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`, run locally for both document and query embeddings.
- **Vector database:** LanceDB with a persistent local table.
- **PDF extraction:** PyMuPDF.
- **Chunk representation:** LlamaIndex `TextNode` objects with source and page metadata.
- **UI and API client:** Streamlit and the OpenAI Python SDK.

Use Python 3.11 or newer. The first index build downloads the embedding model; the first chat question loads it for retrieval.

## Setup

1. Create and activate a virtual environment, then install dependencies:

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

2. Provide an OpenRouter API key. You can enter it in the app sidebar, set the `OPENROUTER_API_KEY` environment variable, or create `.streamlit/secrets.toml`:

   ```toml
   OPENROUTER_API_KEY = "your-openrouter-key"
   ```

   Never commit the secrets file or put API keys in source code.

3. Build the local index and start the app:

   ```powershell
   python ingest.py
   python -m streamlit run app.py
   ```

   You can also build or refresh the index with the button in the app sidebar. The index is stored under `data/lancedb/`.

## Chunking and retrieval

Text is extracted page by page, retaining the PDF filename and 1-based page number. Each page is split into **300-character chunks with 100 characters of overlap**. These sizes are measured in characters, not tokens; chunks never cross page boundaries. The chunk settings are defined in `rag.py` and used by `ingest.py`.

Chunks and normalized embeddings are stored in the `fashion_pdfs` LanceDB table. A full ingestion replaces the table, so deleted or changed PDFs do not leave stale indexed content. Questions are embedded with the same model and searched against the four nearest chunks. The answer prompt asks the model to use only retrieved context, cite filenames and pages, and say when the documents do not contain the answer. Retrieved passages can be inspected below each answer.

The PDFs must contain selectable text; scanned/image-only documents need OCR before ingestion. Retrieved document text is sent to OpenRouter as part of the chat request, so only index documents you are permitted to share with that provider.
