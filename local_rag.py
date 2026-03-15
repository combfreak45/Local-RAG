import ollama
import chromadb
import os
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Configuration
KNOWLEDGE_DIR = "./my_knowledge"  # The folder where you drop your PDFs
EMBED_MODEL = "qwen3-embedding"
CHAT_MODEL = "qwen3.5"

# 2. Load ALL PDFs in the folder
print(f"--- Scanning folder: {KNOWLEDGE_DIR} ---")
# glob="./*.pdf" tells it to only look for PDF files
loader = DirectoryLoader(KNOWLEDGE_DIR, glob="./*.pdf", loader_cls=PyPDFLoader)
data = loader.load()

if not data:
    print("No PDFs found! Add some files to your 'my_knowledge' folder.")
    exit()

# 3. Split into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=80)
chunks = text_splitter.split_documents(data)

# 4. Setup Local Vector DB (Persistent)
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="multi_file_rag")

# 5. Ingestion (Only new chunks)
if collection.count() == 0:
    print(f"--- Indexing {len(chunks)} chunks from {len(set(d.metadata['source'] for d in data))} files ---")
    for i, chunk in enumerate(chunks):
        response = ollama.embeddings(model=EMBED_MODEL, prompt=chunk.page_content)
        
        # We now save 'source' (filename) and 'page' in metadata
        collection.add(
            ids=[str(i)],
            embeddings=[response["embedding"]],
            documents=[chunk.page_content],
            metadatas=[{
                "source": os.path.basename(chunk.metadata.get("source", "Unknown")), 
                "page": chunk.metadata.get("page", "N/A")
            }]
        )
else:
    print(f"--- Using existing index with {collection.count()} chunks ---")

# 6. The Chat Loop
print("\n" + "="*30)
print("MULTI-FILE RAG CHAT ACTIVE")
print("I have read all PDFs in your folder.")
print("="*30)

while True:
    query = input("\n[You]: ")
    if query.lower() in ['exit', 'quit', 'q']: break

    # Retrieval
    query_embed = ollama.embeddings(model=EMBED_MODEL, prompt=query)["embedding"]
    results = collection.query(query_embeddings=[query_embed], n_results=3) # Increased results for multi-file
    
    context = "\n\n".join(results['documents'][0])
    
    # Extract source and page info for the citations
    sources = [f"{m['source']} (Pg. {m['page']})" for m in results['metadatas'][0]]
    unique_sources = list(set(sources)) # Remove duplicates

    # Generation
    print(f"\n[Qwen 3.5]: ", end="", flush=True)
    response_stream = ollama.generate(
        model=CHAT_MODEL,
        prompt=f"Context: {context}\n\nQuestion: {query}\n\nAnswer using the context. Cite your sources using the filenames provided. Sources: {', '.join(unique_sources)}",
        stream=True 
    )

    for chunk in response_stream:
        print(chunk['response'], end="", flush=True)
    print("\n")