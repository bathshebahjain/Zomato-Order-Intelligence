# Part D – Task 2: Retrieval Index Construction

## Objective
Build a persistent vector retrieval index from the customer support knowledge base.

## Knowledge Base
- Source: data/help_center.json
- Policy documents: 18
- Unique policy IDs: 18
- Longest document: ZPOL-RF-02
- Longest document length: 130 characters

## Text Splitting
- Splitter: RecursiveCharacterTextSplitter
- Chunk size: 300
- Chunk overlap: 0
- Original documents: 18
- Chunks created: 18

Each policy document was shorter than the configured chunk size, so each remained a single chunk.

## Embedding Model
- Model: sentence-transformers/all-MiniLM-L6-v2
- Embedding dimensions: 384
- Embeddings normalised: Yes

## ChromaDB Configuration
- Collection: help_center
- Distance metric: cosine
- Persistent storage: chroma_db/
- Documents stored: 18

## Verification
The persistent collection was reopened successfully after index creation. It returned 18 stored documents and confirmed the cosine distance configuration.

## Generated Files
- scripts/partD_build_index.py
- chroma_db/
- reports/partD_retrieval_index.md
