import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "help_center.json"
DB_PATH = BASE_DIR / "chroma_db"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "help_center"

def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        policies = json.load(f)

    documents = [
        f"Policy ID: {item['doc_id']}\n{item['text']}"
        for item in policies
    ]
    ids = [item["doc_id"] for item in policies]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate policy IDs found.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=0
    )
    chunks = splitter.create_documents(documents)

    chunk_texts = [chunk.page_content for chunk in chunks]
    chunk_ids = [f"{ids[i]}_{j}" for i in range(len(ids))
                 for j in range(sum(1 for c in chunks[:i]))]

    # Each policy is currently shorter than 300 characters.
    chunk_ids = [item["doc_id"] for item in policies]

    print("Policy documents:", len(documents))
    print("Chunks created:", len(chunk_texts))
    print("Unique policy IDs:", len(set(ids)))
    print("Longest document length:", max(len(x["text"]) for x in policies))

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        chunk_texts,
        normalize_embeddings=True
    )

    print("Embedding dimensions:", embeddings.shape[1])

    client = chromadb.PersistentClient(path=str(DB_PATH))

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        ids=chunk_ids,
        documents=chunk_texts,
        embeddings=embeddings.tolist()
    )

    print("Collection created:", COLLECTION_NAME)
    print("Stored documents:", collection.count())
    print("Persistent database:", DB_PATH)

if __name__ == "__main__":
    main()
