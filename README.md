# Local RAG System

This project is a **Local Retrieval-Augmented Generation (RAG) system** built in Python. It allows you to chat with your local documents (e.g., PDFs) securely and privately on your own machine. The application uses [Ollama](https://ollama.com/) to run local language models and [ChromaDB](https://www.trychroma.com/) as a persistent vector database to store document embeddings.

## How It Works

1. **Document Loading**: Reads all PDF files dropped in the `my_knowledge` directory and breaks the text down into small semantic chunks.
2. **Embedding & Storage**: Converts those chunks into numerical embeddings (using a local embedding model) and stores them in a local ChromaDB database (`./chroma_db`).
3. **Retrieval**: When you ask a question, it finds the most relevant paragraphs from the ChromaDB database using vector similarity search.
4. **Generation**: The context is fed to a local LLM via Ollama which generates an accurate answer citing specific files and pages in the documentation.

---

## Setup Instructions

### 1. Prerequisites
- **Python 3.8+** installed on your system.
- **Ollama** installed on your system. Download and install it from [ollama.com](https://ollama.com/download).

### 2. Install Python Dependencies
Create a virtual environment (optional but recommended) and install the necessary Python packages:

```bash
# Optional: Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate

# Install the required libraries
pip install ollama chromadb langchain-community langchain-text-splitters pypdf
```

### 3. Setup Local LLM Models
Ensure Ollama is running in the background. Then, pull the required models specified in the script down to your local machine:

```bash
ollama pull qwen3-embedding
ollama pull qwen3.5
```

*(Note: If those exact model tags are unavailable in Ollama, you can change the `EMBED_MODEL` and `CHAT_MODEL` at the top of `local_rag.py` to models you already have downloaded, like `mxbai-embed-large` for embeddings or `llama3` for chat).*

### 4. Provide Your Knowledge Base
By default, the script scans a folder named `my_knowledge`. 

1. Create a folder named `my_knowledge` in the root directory.
2. Place any number of PDF files inside it. The script will automatically load and index all of them!

### 5. Run the Application
Start the Local RAG application by running:

```bash
python local_rag.py
```

- When run for the **first time**, it will parse all PDFs and create the embeddings in the `./chroma_db` folder (this may take a moment depending on the size and number of PDFs).
- On **subsequent runs**, it will skip indexing and load the database almost instantly.
- Type your questions inside the interactive prompt, or type `exit`/`quit` to stop.
