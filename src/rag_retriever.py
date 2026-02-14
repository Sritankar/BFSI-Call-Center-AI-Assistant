"""
RAG Layer - Tier 3 Response Layer
Retrieves relevant information from knowledge base for complex queries
FAISS version – stable on latest Python
"""

from pathlib import Path
from typing import List, Optional
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from loguru import logger


class RAGRetriever:
    def __init__(
        self,
        knowledge_base_path: str,
        embedding_model: str,
        chunk_size: int = 512,
        top_k: int = 3,
        threshold: float = 0.6
    ):
        """
        Initialize RAG retriever.

        Args:
            knowledge_base_path: Folder containing .txt files
            embedding_model: Sentence transformer model
            chunk_size: Chunk size in tokens approx
            top_k: Number of docs to retrieve
            threshold: Minimum similarity score
        """

        self.knowledge_base_path = Path(knowledge_base_path)
        self.chunk_size = chunk_size
        self.top_k = top_k
        self.threshold = threshold

        # Embedding model
        self.encoder = SentenceTransformer(embedding_model)

        # Storage
        self.documents = []
        self.metadata = []
        self.index = None

        logger.info("FAISS RAG Retriever initialized")

        # Automatically index documents
        self.index_knowledge_base()

    def index_knowledge_base(self):
        """Index all knowledge base documents."""

        if not self.knowledge_base_path.exists():
            logger.warning(f"Knowledge base path {self.knowledge_base_path} does not exist")
            return

        logger.info("Indexing knowledge base documents...")

        documents = []
        metadata = []

        for file_path in self.knowledge_base_path.glob("*.txt"):
            logger.info(f"Processing {file_path.name}")

            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            chunks = self._create_chunks(content)

            for chunk in chunks:
                documents.append(chunk)
                metadata.append({"source": file_path.name})

        if not documents:
            logger.warning("No documents found to index")
            return

        # Create embeddings
        embeddings = self.encoder.encode(documents, convert_to_numpy=True)

        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)

        # Build FAISS index (cosine similarity)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        self.documents = documents
        self.metadata = metadata

        logger.info(f"Indexed {len(documents)} chunks")

    def _create_chunks(self, text: str) -> List[str]:
        """Split text into overlapping chunks."""
        words = text.split()
        chunks = []

        chunk_size_words = self.chunk_size // 4
        overlap_words = 50 // 4

        for i in range(0, len(words), chunk_size_words - overlap_words):
            chunk = " ".join(words[i:i + chunk_size_words])
            if chunk.strip():
                chunks.append(chunk)

        return chunks

    def retrieve(self, query: str) -> Optional[str]:
        """Retrieve relevant context for a query."""

        if self.index is None:
            logger.warning("Index not initialized")
            return None

        # Encode query
        query_embedding = self.encoder.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)

        # Search index
        scores, indices = self.index.search(query_embedding, self.top_k)

        relevant_docs = []

        for idx, score in zip(indices[0], scores[0]):
            if idx == -1:
                continue

            if score >= self.threshold:
                relevant_docs.append({
                    "text": self.documents[idx],
                    "source": self.metadata[idx]["source"],
                    "score": float(score)
                })

        if not relevant_docs:
            logger.info("No relevant documents found")
            return None

        # Combine retrieved text
        context = "\n\n".join(
            f"[Source: {doc['source']}]\n{doc['text']}"
            for doc in relevant_docs
        )

        logger.info(f"Retrieved {len(relevant_docs)} relevant documents")
        return context

    def is_complex_query(self, query: str) -> bool:
        """Determine if query needs RAG retrieval."""

        complex_indicators = [
            "how", "why", "explain", "detail", "breakdown",
            "calculate", "formula", "policy", "rule",
            "terms", "conditions", "penalty", "charges"
        ]

        query_lower = query.lower()
        return any(indicator in query_lower for indicator in complex_indicators)
