"""
rag_agent.py
------------
RAG (Retrieval-Augmented Generation) agent with A2A protocol.
Implements document retrieval and context-aware question answering.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime
from typing import Any, Optional

import anthropic
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# Import RAG components
from vector_db_manager import get_vector_db
from document_processor import get_document_processor
from retrieval_service import get_retrieval_service

# ── Anthropic client ──────────────────────────────────────────────────────────

claude = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))
MODEL = "claude-sonnet-4-20250514"

app = FastAPI(title="RAG Agent", version="1.0.0")

AGENT_PORT = 9998


# ── A2A data models ────────────────────────────────────────────────────────────

class TextPart(BaseModel):
    kind: str = "text"
    text: str


class Message(BaseModel):
    role: str = "user"
    parts: list[TextPart]


class TaskRequest(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    message: Message


class TaskStatus(BaseModel):
    state: str
    message: str | None = None
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class TaskResult(BaseModel):
    parts: list[TextPart]


class TaskResponse(BaseModel):
    id: str
    status: TaskStatus
    result: TaskResult | None = None


# ── Agent Card ─────────────────────────────────────────────────────────────────

AGENT_CARD: dict[str, Any] = {
    "name": "rag-agent",
    "description": (
        "RAG (Retrieval-Augmented Generation) agent that answers questions "
        "using retrieved document context. Supports PDF, DOCX, TXT, and Markdown files. "
        "Processes documents, stores embeddings in vector database, and provides "
        "context-aware responses with source attribution."
    ),
    "version": "1.0.0",
    "url": f"http://localhost:{AGENT_PORT}",
    "capabilities": {"streaming": False, "pushNotifications": False},
    "skills": [
        {
            "id": "answer_question",
            "name": "Answer questions with context",
            "description": "Answer questions using retrieved document context with source attribution",
            "inputModes": ["text"],
            "outputModes": ["text"],
        },
        {
            "id": "ingest_documents",
            "name": "Ingest documents",
            "description": "Process and store documents from a directory into the vector database",
            "inputModes": ["text"],
            "outputModes": ["text"],
        },
        {
            "id": "search_documents",
            "name": "Search documents",
            "description": "Search for similar documents without answering a specific question",
            "inputModes": ["text"],
            "outputModes": ["text"],
        },
    ],
    "defaultInputModes": ["text"],
    "defaultOutputModes": ["text"],
}


# ══════════════════════════════════════════════════════════════════════════════
# RAG System Prompts and Functions
# ══════════════════════════════════════════════════════════════════════════════

RAG_SYSTEM_PROMPT = """You are a helpful assistant that answers questions using retrieved document context.

Your role:
1. Use the provided context to answer questions accurately
2. Always cite sources when referencing information from the context
3. If the context doesn't contain the answer, say so clearly
4. Be concise but thorough
5. If information is missing from the context, acknowledge this limitation

Context format:
[Source: filename, Chunk X]
content

When answering:
- Start with a direct answer to the question
- Include relevant details from the context
- Cite sources using [Source: filename] notation
- If you cannot answer from the context, state this clearly"""


def generate_rag_response(query: str, context: str) -> str:
    """
    Generate a response using RAG approach.
    
    Args:
        query: User's question
        context: Retrieved document context
    
    Returns:
        Generated response
    """
    if not context or context.strip() == "":
        return "I don't have any relevant documents in my knowledge base to answer your question. Please ingest documents first using the ingest_documents skill."
    
    try:
        resp = claude.messages.create(
            model=MODEL,
            max_tokens=2048,
            system=RAG_SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {query}"
                }
            ],
        )
        return resp.content[0].text
    except anthropic.APIError as exc:
        return f"Error generating response: {str(exc)}"


def ingest_documents(directory: str) -> str:
    """
    Ingest documents from a directory into the vector database.
    
    Args:
        directory: Path to directory containing documents
    
    Returns:
        Status message
    """
    try:
        # Get processors
        doc_processor = get_document_processor()
        vector_db = get_vector_db()
        
        # Process documents
        print(f"[RAG Agent] Processing documents from {directory}")
        processed_docs = doc_processor.process_directory(directory)
        
        if not processed_docs:
            return f"No documents found in {directory}"
        
        # Prepare for vector database
        texts, metadatas, ids = doc_processor.prepare_for_vector_db(processed_docs)
        
        # Add to vector database
        vector_db.add_documents(texts, metadatas, ids)
        
        return f"Successfully ingested {len(processed_docs)} documents ({len(texts)} chunks) from {directory}"
    
    except Exception as exc:
        return f"Error ingesting documents: {str(exc)}"


def search_documents(query: str) -> str:
    """
    Search for similar documents without answering a question.
    
    Args:
        query: Search query
    
    Returns:
        Search results summary
    """
    try:
        retrieval_service = get_retrieval_service()
        result = retrieval_service.retrieve(query)
        
        if not result.chunks:
            return f"No documents found matching: {query}"
        
        summary = f"Found {len(result.chunks)} relevant chunks for query: {query}\n\n"
        summary += "Sources:\n"
        
        for i, chunk in enumerate(result.chunks, 1):
            source = chunk.metadata.get("file_name", "unknown")
            chunk_index = chunk.metadata.get("chunk_index", 0)
            summary += f"{i}. {source} (chunk {chunk_index})\n"
            summary += f"   Preview: {chunk.text[:200]}...\n\n"
        
        return summary
    
    except Exception as exc:
        return f"Error searching documents: {str(exc)}"


def extract_skill_and_query(user_text: str) -> tuple[str, str]:
    """
    Extract skill and query from user text.
    Supports natural language requests.
    
    Args:
        user_text: User's input text
    
    Returns:
        Tuple of (skill, query)
    """
    user_text_lower = user_text.lower()
    
    # Check for ingest request
    if "ingest" in user_text_lower or "process" in user_text_lower:
        # Extract directory path
        if "from" in user_text_lower:
            parts = user_text_lower.split("from")
            if len(parts) > 1:
                directory = parts[1].strip().strip('"').strip("'")
                return "ingest_documents", directory
        return "ingest_documents", user_text  # Let the handler parse it
    
    # Check for search request
    if "search" in user_text_lower and "not answer" in user_text_lower:
        # Extract search query
        query = user_text_lower.replace("search", "").replace("not answer", "").strip()
        return "search_documents", query
    
    # Default to answer_question
    return "answer_question", user_text


# ── A2A endpoints ─────────────────────────────────────────────────────────────

@app.get("/.well-known/agent.json")
async def agent_card():
    return JSONResponse(content=AGENT_CARD)


@app.get("/")
async def root():
    return JSONResponse(content=AGENT_CARD)


@app.post("/tasks/send")
async def handle_task(task: TaskRequest) -> TaskResponse:
    """
    A2A entrypoint. Routes requests to appropriate RAG skills.
    """
    user_text = "\n".join(
        p.text for p in task.message.parts if p.kind == "text"
    ).strip()

    if not user_text:
        raise HTTPException(status_code=400, detail="No text content in task message")

    print(f"\n[RAG Agent] task {task.id[:8]}…: {user_text[:80]}")

    try:
        # Determine skill and extract query
        skill, query = extract_skill_and_query(user_text)
        
        print(f"[RAG Agent] Using skill: {skill}")
        
        # Route to appropriate skill
        if skill == "ingest_documents":
            answer = ingest_documents(query)
        elif skill == "search_documents":
            answer = search_documents(query)
        else:  # answer_question
            # Get retrieval service and retrieve context
            retrieval_service = get_retrieval_service()
            retrieval_result = retrieval_service.retrieve(query)
            
            # Generate RAG response
            answer = generate_rag_response(query, retrieval_result.context)
            
            # Add source summary if available
            if retrieval_result.chunks:
                source_summary = retrieval_service.get_source_summary(retrieval_result.chunks)
                answer += f"\n\n---\n**Sources used:** {source_summary['unique_sources']} documents, {source_summary['total_chunks']} chunks"
    
    except Exception as exc:
        return TaskResponse(
            id=task.id,
            status=TaskStatus(state="failed", message=str(exc)),
        )

    return TaskResponse(
        id=task.id,
        status=TaskStatus(state="completed"),
        result=TaskResult(parts=[TextPart(kind="text", text=answer)]),
    )


@app.post("/tasks/sendSubscribe")
async def handle_task_streaming(task: TaskRequest):
    """Streaming stub — delegates to synchronous handler."""
    return await handle_task(task)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=AGENT_PORT)