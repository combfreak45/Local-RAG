import ollama
import chromadb
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Configuration
KNOWLEDGE_FILE = "my_knowledge/Mobile-UI_Testing.pdf" 
EMBED_MODEL = "qwen3-embedding"
CHAT_MODEL = "qwen3.5"

# 2. Load and Chunk (This happens once)
print("--- Loading Document ---")
loader = PyPDFLoader(KNOWLEDGE_FILE)
data = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=80)
chunks = text_splitter.split_documents(data)

# 3. Setup Local Vector DB (Persistent)
# This saves the 'vault' to a folder so it's ready next time
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="local_qwen_rag")

# 4. Ingestion (Only if the vault is empty)
if collection.count() == 0:
    print(f"--- Indexing {len(chunks)} chunks using {EMBED_MODEL} ---")
    for i, chunk in enumerate(chunks):
        response = ollama.embeddings(model=EMBED_MODEL, prompt=chunk.page_content)
        collection.add(
            ids=[str(i)],
            embeddings=[response["embedding"]],
            documents=[chunk.page_content],
            metadatas=[{"page": chunk.metadata.get("page", "N/A")}]
        )
else:
    print(f"--- Using existing index ({collection.count()} chunks) ---")

# 5. The Chat Loop
print("\n" + "="*30)
print("LOCAL RAG CHAT ACTIVE")
print("Type 'exit' or 'quit' to stop.")
print("="*30)

while True:
    query = input("\n[You]: ")
    
    if query.lower() in ['exit', 'quit', 'q']:
        print("Goodbye!")
        break

    # Retrieval
    query_embed = ollama.embeddings(model=EMBED_MODEL, prompt=query)["embedding"]
    results = collection.query(query_embeddings=[query_embed], n_results=2)
    
    context = "\n\n".join(results['documents'][0])
    pages = [str(m['page']) for m in results['metadatas'][0]]

    # Generation
    print("\n[Qwen 3.5]: ", end="", flush=True)
    
    # We use 'stream=True' to make it feel like ChatGPT typing
    response_stream = ollama.generate(
        model=CHAT_MODEL,
        prompt=f"Context: {context}\n\nQuestion: {query}\n\nAnswer using only the context. Reference Page(s): {', '.join(pages)}",
        stream=True 
    )

    for chunk in response_stream:
        print(chunk['response'], end="", flush=True)
    print("\n")