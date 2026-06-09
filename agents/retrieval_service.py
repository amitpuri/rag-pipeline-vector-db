"""
retrieval_service.py
--------------------
Retrieval service for RAG pipeline.
Handles similarity search and context construction.
"""

import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from vector_db_manager import VectorDatabaseManager, DocumentChunk, get_vector_db


@dataclass
class RetrievalResult:
    """Represents a retrieval result with context."""
    query: str
    chunks: List[DocumentChunk]
    context: str
    metadata: Dict[str, Any]


class RetrievalService:
    """
    Service for retrieving relevant document chunks and constructing context.
    """
    
    def __init__(
        self,
        vector_db: Optional[VectorDatabaseManager] = None,
        top_k: int = 5,
        min_relevance_score: float = 0.0,
        max_context_length: int = 4000
    ):
        """
        Initialize the retrieval service.
        
        Args:
            vector_db: Vector database manager (uses singleton if not provided)
            top_k: Number of chunks to retrieve
            min_relevance_score: Minimum relevance score (if available)
            max_context_length: Maximum length of context string
        """
        self.vector_db = vector_db or get_vector_db()
        self.top_k = top_k
        self.min_relevance_score = min_relevance_score
        self.max_context_length = max_context_length
        
        print(f"[RetrievalService] Initialized with top_k={top_k}, max_context={max_context_length}")
    
    def retrieve(self, query: str, **filters) -> RetrievalResult:
        """
        Retrieve relevant document chunks for a query.
        
        Args:
            query: Search query
            **filters: Additional filters for vector database query
        
        Returns:
            RetrievalResult with chunks and context
        """
        # Query vector database
        chunks = self.vector_db.query(
            query_text=query,
            n_results=self.top_k,
            where=filters.get('where'),
            where_document=filters.get('where_document')
        )
        
        # Filter by relevance score if available
        if self.min_relevance_score > 0:
            # Note: ChromaDB doesn't return scores by default
            # This would need to be implemented if using a different vector DB
            pass
        
        # Construct context
        context = self._construct_context(chunks)
        
        # Prepare metadata
        metadata = {
            "num_chunks_retrieved": len(chunks),
            "query_length": len(query),
            "context_length": len(context),
            "sources": [chunk.metadata.get("file_name", "unknown") for chunk in chunks]
        }
        
        print(f"[RetrievalService] Retrieved {len(chunks)} chunks, context length: {len(context)}")
        
        return RetrievalResult(
            query=query,
            chunks=chunks,
            context=context,
            metadata=metadata
        )
    
    def _construct_context(self, chunks: List[DocumentChunk]) -> str:
        """
        Construct context string from document chunks.
        
        Args:
            chunks: List of document chunks
        
        Returns:
            Formatted context string
        """
        if not chunks:
            return ""
        
        context_parts = []
        current_length = 0
        
        for i, chunk in enumerate(chunks):
            # Format the chunk with source information
            source = chunk.metadata.get("file_name", "unknown")
            chunk_index = chunk.metadata.get("chunk_index", i)
            
            formatted_chunk = f"[Source: {source}, Chunk {chunk_index}]\n{chunk.text}"
            
            # Check if adding this chunk would exceed max length
            if current_length + len(formatted_chunk) > self.max_context_length:
                break
            
            context_parts.append(formatted_chunk)
            current_length += len(formatted_chunk) + 2  # +2 for separator
        
        return "\n\n---\n\n".join(context_parts)
    
    def retrieve_with_expansion(
        self,
        query: str,
        num_expansions: int = 3,
        **filters
    ) -> RetrievalResult:
        """
        Retrieve with query expansion (multiple related searches).
        
        Args:
            query: Original query
            num_expansions: Number of expansion queries
            **filters: Additional filters
        
        Returns:
            RetrievalResult with expanded retrieval
        """
        # Get initial results
        initial_result = self.retrieve(query, **filters)
        
        # For now, just return the initial results
        # Query expansion would require generating related queries
        # This could be enhanced with LLM-based expansion
        
        return initial_result
    
    def retrieve_by_metadata(
        self,
        query: str,
        metadata_filter: Dict[str, Any],
        **filters
    ) -> RetrievalResult:
        """
        Retrieve chunks filtering by specific metadata.
        
        Args:
            query: Search query
            metadata_filter: Metadata key-value pairs to filter by
            **filters: Additional filters
        
        Returns:
            RetrievalResult with filtered chunks
        """
        # Combine metadata filters
        where = filters.get('where', {})
        where.update(metadata_filter)
        
        return self.retrieve(query, where=where, **{k: v for k, v in filters.items() if k != 'where'})
    
    def get_source_summary(self, chunks: List[DocumentChunk]) -> Dict[str, Any]:
        """
        Get a summary of sources in the retrieval results.
        
        Args:
            chunks: List of document chunks
        
        Returns:
            Dictionary with source statistics
        """
        source_counts = {}
        file_types = {}
        
        for chunk in chunks:
            file_name = chunk.metadata.get("file_name", "unknown")
            file_type = chunk.metadata.get("file_type", "unknown")
            
            source_counts[file_name] = source_counts.get(file_name, 0) + 1
            file_types[file_type] = file_types.get(file_type, 0) + 1
        
        return {
            "total_chunks": len(chunks),
            "unique_sources": len(source_counts),
            "source_distribution": source_counts,
            "file_type_distribution": file_types
        }


# Singleton instance
_retrieval_service_instance: Optional[RetrievalService] = None


def get_retrieval_service() -> RetrievalService:
    """Get or create the singleton RetrievalService instance."""
    global _retrieval_service_instance
    if _retrieval_service_instance is None:
        top_k = int(os.getenv("TOP_K", "5"))
        max_context_length = int(os.getenv("MAX_CONTEXT_LENGTH", "4000"))
        _retrieval_service_instance = RetrievalService(
            top_k=top_k,
            max_context_length=max_context_length
        )
    return _retrieval_service_instance


def reset_retrieval_service():
    """Reset the singleton instance (useful for testing)."""
    global _retrieval_service_instance
    _retrieval_service_instance = None