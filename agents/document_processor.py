"""
document_processor.py
---------------------
Document ingestion and processing for RAG pipeline.
Handles PDF, TXT, DOCX, and Markdown files.
"""

import os
from typing import List, Dict, Any, Optional
from pathlib import Path
import hashlib
from datetime import datetime
from dataclasses import dataclass

# Document processing libraries
from pypdf import PdfReader
from docx import Document as DocxDocument
import markdown


@dataclass
class ProcessedDocument:
    """Represents a processed document with chunks."""
    file_path: str
    file_name: str
    file_type: str
    content: str
    chunks: List[str]
    metadata: Dict[str, Any]
    processed_at: str


class DocumentProcessor:
    """
    Process documents for RAG pipeline.
    Supports multiple file formats and chunking strategies.
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        max_chunks: int = 100
    ):
        """
        Initialize the document processor.
        
        Args:
            chunk_size: Maximum size of each chunk in characters
            chunk_overlap: Overlap between chunks in characters
            max_chunks: Maximum number of chunks per document
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_chunks = max_chunks
        
        print(f"[DocProcessor] Initialized with chunk_size={chunk_size}, overlap={chunk_overlap}")
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF file."""
        try:
            reader = PdfReader(file_path)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
            return text.strip()
        except Exception as e:
            raise ValueError(f"Error processing PDF: {str(e)}")
    
    def extract_text_from_docx(self, file_path: str) -> str:
        """Extract text from DOCX file."""
        try:
            doc = DocxDocument(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text.strip()
        except Exception as e:
            raise ValueError(f"Error processing DOCX: {str(e)}")
    
    def extract_text_from_txt(self, file_path: str) -> str:
        """Extract text from TXT file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            # Try with different encoding
            try:
                with open(file_path, 'r', encoding='latin-1') as f:
                    return f.read()
            except Exception as e:
                raise ValueError(f"Error processing TXT: {str(e)}")
        except Exception as e:
            raise ValueError(f"Error processing TXT: {str(e)}")
    
    def extract_text_from_markdown(self, file_path: str) -> str:
        """Extract text from Markdown file (returns raw markdown)."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            raise ValueError(f"Error processing Markdown: {str(e)}")
    
    def extract_text(self, file_path: str) -> str:
        """
        Extract text from a file based on its extension.
        
        Args:
            file_path: Path to the file
        
        Returns:
            Extracted text
        """
        file_extension = Path(file_path).suffix.lower()
        
        extractors = {
            '.pdf': self.extract_text_from_pdf,
            '.docx': self.extract_text_from_docx,
            '.txt': self.extract_text_from_txt,
            '.md': self.extract_text_from_markdown,
        }
        
        extractor = extractors.get(file_extension)
        if extractor is None:
            raise ValueError(f"Unsupported file type: {file_extension}")
        
        return extractor(file_path)
    
    def chunk_text(self, text: str, metadata: Dict[str, Any]) -> List[str]:
        """
        Split text into chunks with overlap.
        
        Args:
            text: Text to chunk
            metadata: Metadata to include with each chunk
        
        Returns:
            List of text chunks
        """
        if not text or len(text) <= self.chunk_size:
            return [text] if text else []
        
        chunks = []
        start = 0
        chunk_count = 0
        
        while start < len(text) and chunk_count < self.max_chunks:
            end = start + self.chunk_size
            
            # Try to break at a sentence boundary
            if end < len(text):
                # Look for sentence endings
                sentence_endings = ['. ', '! ', '? ', '\n']
                for ending in sentence_endings:
                    last_ending = text.rfind(ending, start, end)
                    if last_ending != -1:
                        end = last_ending + len(ending)
                        break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
                chunk_count += 1
            
            start = end - self.chunk_overlap
            if start < 0:
                start = end
        
        return chunks
    
    def process_file(
        self,
        file_path: str,
        additional_metadata: Optional[Dict[str, Any]] = None
    ) -> ProcessedDocument:
        """
        Process a single file.
        
        Args:
            file_path: Path to the file
            additional_metadata: Additional metadata to include
        
        Returns:
            ProcessedDocument with chunks
        """
        file_path = os.path.abspath(file_path)
        file_name = os.path.basename(file_path)
        file_type = Path(file_path).suffix.lower()
        
        # Extract text
        content = self.extract_text(file_path)
        
        # Generate base metadata
        file_size = os.path.getsize(file_path)
        file_hash = hashlib.md5(content.encode()).hexdigest()
        
        metadata = {
            "file_path": file_path,
            "file_name": file_name,
            "file_type": file_type,
            "file_size": file_size,
            "file_hash": file_hash,
            "processed_at": datetime.utcnow().isoformat(),
        }
        
        if additional_metadata:
            metadata.update(additional_metadata)
        
        # Chunk the text
        chunks = self.chunk_text(content, metadata)
        
        print(f"[DocProcessor] Processed {file_name}: {len(chunks)} chunks, {len(content)} characters")
        
        return ProcessedDocument(
            file_path=file_path,
            file_name=file_name,
            file_type=file_type,
            content=content,
            chunks=chunks,
            metadata=metadata,
            processed_at=metadata["processed_at"]
        )
    
    def process_directory(
        self,
        directory: str,
        recursive: bool = True,
        file_extensions: Optional[List[str]] = None,
        additional_metadata: Optional[Dict[str, Any]] = None
    ) -> List[ProcessedDocument]:
        """
        Process all files in a directory.
        
        Args:
            directory: Directory to process
            recursive: Whether to process subdirectories
            file_extensions: List of file extensions to process (default: all supported)
            additional_metadata: Additional metadata to include with all files
        
        Returns:
            List of ProcessedDocuments
        """
        directory = os.path.abspath(directory)
        
        if file_extensions is None:
            file_extensions = ['.pdf', '.docx', '.txt', '.md']
        
        processed_docs = []
        
        # Find all files
        if recursive:
            pattern = "**/*"
        else:
            pattern = "*"
        
        for file_path in Path(directory).glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in file_extensions:
                try:
                    doc = self.process_file(str(file_path), additional_metadata)
                    processed_docs.append(doc)
                except Exception as e:
                    print(f"[DocProcessor] Error processing {file_path}: {str(e)}")
        
        print(f"[DocProcessor] Processed {len(processed_docs)} documents from {directory}")
        return processed_docs
    
    def prepare_for_vector_db(
        self,
        processed_docs: List[ProcessedDocument]
    ) -> tuple[List[str], List[Dict[str, Any]], List[str]]:
        """
        Prepare processed documents for vector database insertion.
        
        Args:
            processed_docs: List of ProcessedDocuments
        
        Returns:
            Tuple of (texts, metadatas, ids)
        """
        all_texts = []
        all_metadatas = []
        all_ids = []
        
        for doc in processed_docs:
            for i, chunk in enumerate(doc.chunks):
                # Create chunk-specific metadata
                chunk_metadata = doc.metadata.copy()
                chunk_metadata.update({
                    "chunk_index": i,
                    "total_chunks": len(doc.chunks),
                    "chunk_size": len(chunk)
                })
                
                all_texts.append(chunk)
                all_metadatas.append(chunk_metadata)
                all_ids.append(f"{doc.file_name}_chunk_{i}")
        
        print(f"[DocProcessor] Prepared {len(all_texts)} chunks for vector database")
        return all_texts, all_metadatas, all_ids


# Singleton instance
_document_processor_instance: Optional[DocumentProcessor] = None


def get_document_processor() -> DocumentProcessor:
    """Get or create the singleton DocumentProcessor instance."""
    global _document_processor_instance
    if _document_processor_instance is None:
        chunk_size = int(os.getenv("CHUNK_SIZE", "1000"))
        chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "200"))
        _document_processor_instance = DocumentProcessor(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    return _document_processor_instance


def reset_document_processor():
    """Reset the singleton instance (useful for testing)."""
    global _document_processor_instance
    _document_processor_instance = None