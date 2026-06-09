"""
vector_db_manager.py
--------------------
Vector database integration for RAG pipeline.
Supports ChromaDB for document storage and similarity search.
"""

import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
import hashlib


@dataclass
class DocumentChunk:
    """Represents a chunk of text with metadata."""
    id: str
    text: str
    metadata: Dict[str, Any]
    embedding: Optional[List[float]] = None


class VectorDatabaseManager:
    """
    Manages vector database operations for RAG pipeline.
    Handles document storage, retrieval, and similarity search.
    """
    
    def __init__(
        self,
        persist_directory: str = "./data/chroma_db",
        collection_name: str = "documents",
        embedding_model: str = "all-MiniLM-L6-v2"
    ):
        """
        Initialize the vector database manager.
        
        Args:
            persist_directory: Directory to persist the database
            collection_name: Name of the collection
            embedding_model: Name of the sentence-transformers model
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model
        
        # Create persist directory if it doesn't exist
        os.makedirs(persist_directory, exist_ok=True)
        
        # Initialize embedding function
        self.embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embedding_model
        )
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
            metadata={"description": "RAG document collection"}
        )
        
        print(f"[VectorDB] Initialized ChromaDB at {persist_directory}")
        print(f"[VectorDB] Collection '{collection_name}' has {self.collection.count()} documents")
    
    def generate_document_id(self, text: str, metadata: Dict[str, Any]) -> str:
        """Generate a unique ID for a document chunk."""
        content = f"{text}_{str(metadata)}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def add_documents(
        self,
        texts: List[str],
        metadatas: List[Dict[str, Any]],
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """
        Add documents to the vector database.
        
        Args:
            texts: List of text chunks
            metadatas: List of metadata dictionaries
            ids: Optional list of document IDs (auto-generated if not provided)
        
        Returns:
            List of document IDs
        """
        if len(texts) != len(metadatas):
            raise ValueError("Number of texts must match number of metadatas")
        
        if ids is None:
            ids = [self.generate_document_id(text, meta) for text, meta in zip(texts, metadatas)]
        
        # Add documents to collection
        self.collection.add(
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"[VectorDB] Added {len(texts)} documents to collection")
        return ids
    
    def query(
        self,
        query_text: str,
        n_results: int = 5,
        where: Optional[Dict[str, Any]] = None,
        where_document: Optional[Dict[str, Any]] = None
    ) -> List[DocumentChunk]:
        """
        Query the vector database for similar documents.
        
        Args:
            query_text: Query text
            n_results: Number of results to return
            where: Metadata filter
            where_document: Document content filter
        
        Returns:
            List of relevant document chunks
        """
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results,
            where=where,
            where_document=where_document
        )
        
        # Convert results to DocumentChunk objects
        chunks = []
        if results['ids'] and results['ids'][0]:
            for i, doc_id in enumerate(results['ids'][0]):
                chunk = DocumentChunk(
                    id=doc_id,
                    text=results['documents'][0][i],
                    metadata=results['metadatas'][0][i] if results['metadatas'] and results['metadatas'][0] else {},
                    embedding=None  # Embeddings not returned by default
                )
                chunks.append(chunk)
        
        print(f"[VectorDB] Found {len(chunks)} relevant chunks for query")
        return chunks
    
    def get_document(self, doc_id: str) -> Optional[DocumentChunk]:
        """
        Retrieve a specific document by ID.
        
        Args:
            doc_id: Document ID
        
        Returns:
            DocumentChunk if found, None otherwise
        """
        results = self.collection.get(ids=[doc_id])
        
        if results['ids'] and results['ids'][0]:
            return DocumentChunk(
                id=results['ids'][0],
                text=results['documents'][0],
                metadata=results['metadatas'][0] if results['metadatas'] and results['metadatas'][0] else {},
                embedding=None
            )
        return None
    
    def delete_documents(self, ids: List[str]) -> None:
        """
        Delete documents from the collection.
        
        Args:
            ids: List of document IDs to delete
        """
        self.collection.delete(ids=ids)
        print(f"[VectorDB] Deleted {len(ids)} documents from collection")
    
    def update_document(
        self,
        doc_id: str,
        text: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Update a document in the collection.
        
        Args:
            doc_id: Document ID to update
            text: New text (optional)
            metadata: New metadata (optional)
        """
        update_data = {}
        if text is not None:
            update_data['documents'] = [text]
        if metadata is not None:
            update_data['metadatas'] = [metadata]
        
        if update_data:
            self.collection.update(ids=[doc_id], **update_data)
            print(f"[VectorDB] Updated document {doc_id}")
    
    def count_documents(self) -> int:
        """Return the total number of documents in the collection."""
        return self.collection.count()
    
    def clear_collection(self) -> None:
        """Clear all documents from the collection."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_function
        )
        print(f"[VectorDB] Cleared collection '{self.collection_name}'")
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection."""
        return {
            "name": self.collection_name,
            "count": self.collection.count(),
            "persist_directory": self.persist_directory,
            "embedding_model": self.embedding_model_name
        }


# Singleton instance for use across the application
_vector_db_instance: Optional[VectorDatabaseManager] = None


def get_vector_db() -> VectorDatabaseManager:
    """Get or create the singleton VectorDatabaseManager instance."""
    global _vector_db_instance
    if _vector_db_instance is None:
        persist_dir = os.getenv("CHROMA_PERSIST_DIRECTORY", "./data/chroma_db")
        collection_name = os.getenv("CHROMA_COLLECTION_NAME", "documents")
        _vector_db_instance = VectorDatabaseManager(
            persist_directory=persist_dir,
            collection_name=collection_name
        )
    return _vector_db_instance


def reset_vector_db():
    """Reset the singleton instance (useful for testing)."""
    global _vector_db_instance
    _vector_db_instance = None