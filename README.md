# RAG-System-Project

A simple local **Retrieval-Augmented Generation (RAG)** project using:

- **LangChain**
- **Ollama** (`gemma3:1b` for generation, `nomic-embed-text` for embeddings)
- **Chroma** vector store
- **Streamlit** UI (chat-based study assistant)

The project ingests a PDF, splits it into chunks, embeds them, stores them in a vector database, retrieves relevant chunks for a user question, and generates grounded answers from the selected context.

---

## Features

- PDF ingestion with `PyPDFLoader`
- Text chunking with `RecursiveCharacterTextSplitter`
- Local embeddings with Ollama (`nomic-embed-text`)
- Vector search with Chroma
- RAG pipeline with LangChain runnables
- Streamlit chat interface with chat history
- Persistent Chroma DB support (`./chroma_db`)

---

## Project Structure

- `app.py` — Streamlit app for interactive Q&A over a PDF
- `pdf-rag.py` — script-style RAG pipeline example
- `pdf-rag-clean.py` — cleaner CLI version of the RAG workflow
- `Modelfile` — Ollama model config
- `requirements.txt` — pinned Python dependencies
- `data/` — source PDF(s)
- `chroma_db/` — persisted vector database (created at runtime, git-ignored)
- `README.md` — project documentation

---

## How It Works

1. Load a local PDF from `./data/...`
2. Split document into overlapping chunks (`chunk_size=1200`, `chunk_overlap=300`)
3. Generate embeddings with `nomic-embed-text`
4. Store vectors in Chroma (`simple-rag` collection)
5. Retrieve relevant chunks for each question
6. Send context + question to `gemma3:1b`
7. Return response constrained to retrieved context

---

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com/) installed and running locally

Python packages used in code:

- `streamlit`
- `langchain`
- `langchain-community`
- `langchain-core`
- `langchain-text-splitters`
- `langchain-ollama`
- `chromadb`
- `pypdf`
- `ollama` (Python client)

---

## Setup

### 1) Clone the repository

```bash
git clone https://github.com/abubakar2906/RAG-System-Project.git
cd RAG-System-Project
```

### 2) Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate     # macOS/Linux
# .venv\\Scripts\\activate      # Windows PowerShell
```

### 3) Install dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install streamlit langchain langchain-community langchain-core langchain-text-splitters langchain-ollama chromadb pypdf ollama
```

### 4) Start Ollama and pull models

```bash
ollama pull gemma3:1b
ollama pull nomic-embed-text
```

---

## Run

### Streamlit app (recommended)

```bash
streamlit run app.py
```

Then open the local URL shown in terminal (usually `http://localhost:8501`).

### CLI script options

```bash
python pdf-rag.py
# or
python pdf-rag-clean.py
```

---

## Configuration Notes

Current defaults in code:

- LLM model: `gemma3:1b`
- Embedding model: `nomic-embed-text`
- Vector collection: `simple-rag`
- PDF path:
  - `app.py`: `./data/csc-301.pdf`
  - `pdf-rag.py` and `pdf-rag-clean.py`: `./data/BOI.pdf`

If your filenames differ, update `DOC_PATH` in the script you run.

---

## Common Troubleshooting

- **“PDF file not found”**  
  Ensure the file exists in `./data/` and that `DOC_PATH` matches exactly.

- **Model errors from Ollama**  
  Make sure Ollama is running and both models are pulled:  
  `gemma3:1b`, `nomic-embed-text`.

- **Slow first run**  
  Initial embedding/index creation takes time. Subsequent runs are faster when using persisted Chroma data.

- **Dependency/import issues**  
  Re-check virtual environment activation and package installation.

---

## Future Improvements

- Add `.env` support for configurable paths/models
- Add multi-document ingestion
- Add source citation display in answers
- Add Docker setup

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
