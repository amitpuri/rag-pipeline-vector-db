# RAG Pipeline with Vector Database

**Source:** Built on Agent Gateway infrastructure · Part of RAG Agent System · Apache 2.0

---

## What is RAG Pipeline with Vector Database?

The RAG Pipeline with Vector Database is a complete Retrieval-Augmented Generation system that combines document processing, vector embeddings, and context-aware question answering. Built on the Agent Gateway infrastructure, it provides a unified, production-ready solution for document-based AI applications with A2A protocol compliance.

### The problem it solves

| Without RAG Pipeline | With RAG Pipeline |
|---|---|
| Manual document search and reading | Automatic semantic search across documents |
| No source attribution in AI responses | Citations and source tracking for every answer |
| Separate systems for processing and querying | Unified pipeline from ingestion to answering |
| No vector database management | Built-in ChromaDB with persistence |
| Limited to small document sets | Scales to thousands of documents efficiently |
| No integration with agent ecosystems | Full A2A protocol and Agent Gateway support |

### Architecture in one sentence

> Your documents are processed, chunked, and embedded into a vector database; when you ask questions, the system retrieves relevant context and generates accurate answers with source citations using the A2A protocol via Agent Gateway.

### Architecture Diagram

```mermaid
graph TB
    subgraph "Client Layer"
        User[User Query/Document]
        Coordinator[Coordinator Agent]
    end

    subgraph "Agent Gateway - Central Data Plane"
        Gateway[Agent Gateway]
        
        subgraph "Gateway Ports"
            Port3000[Port 3000<br/>A2A / HTTP Traffic]
            Port4000[Port 4000<br/>LLM Gateway]
            Port15000[Port 15000<br/>Admin UI]
        end
        
        subgraph "Gateway Functions"
            Auth[Authentication<br/>JWT / mTLS / OIDC]
            RateLimit[Rate Limiting]
            Audit[Audit Logging]
            OTel[OpenTelemetry Tracing]
            Policy[Policy Enforcement<br/>OPA / Guardrails]
            Routing[Request Routing]
        end
    end

    subgraph "RAG Agent - Port 9998"
        RAGAgent[RAG Agent]
        
        subgraph "A2A Protocol Layer"
            AgentCard[GET /.well-known/agent.json]
            TaskEndpoint[POST /tasks/send]
        end
        
        subgraph "Skills Layer"
            AnswerSkill[answer_question<br/>RAG-based QA]
            IngestSkill[ingest_documents<br/>Document Processing]
            SearchSkill[search_documents<br/>Similarity Search]
        end
        
        subgraph "Components"
            DocProcessor[Document Processor<br/>PDF/DOCX/TXT/MD]
            VectorDB[Vector Database<br/>ChromaDB]
            RetrievalService[Retrieval Service<br/>Similarity Search]
            ClaudeAPI[Claude API<br/>Answer Generation]
        end
    end

    subgraph "Storage Layer"
        Documents[Document Storage<br/>./data/documents]
        ChromaDB[ChromaDB Persistence<br/>./data/chroma_db]
    end

    %% User to Gateway
    User -->|Query/Document| Port3000

    %% Gateway Internal Flow
    Port3000 --> Auth
    Auth --> RateLimit
    RateLimit --> Audit
    Audit --> OTel
    OTel --> Policy
    Policy --> Routing

    %% Gateway to RAG Agent
    Routing -->|A2A Request| RAGAgent

    %% RAG Agent Internal Flow
    RAGAgent --> AgentCard
    RAGAgent --> TaskEndpoint
    TaskEndpoint --> AnswerSkill
    TaskEndpoint --> IngestSkill
    TaskEndpoint --> SearchSkill
    
    %% Skills to Components
    IngestSkill --> DocProcessor
    DocProcessor -->|Text + Metadata| VectorDB
    AnswerSkill --> RetrievalService
    SearchSkill --> RetrievalService
    RetrievalService --> VectorDB
    AnswerSkill --> ClaudeAPI
    
    %% Storage Connections
    DocProcessor -->|Read/Write| Documents
    VectorDB -->|Persistent Storage| ChromaDB
    
    %% Styling
    style Gateway fill:#4a90e2,stroke:#2c5aa0,stroke-width:3px,color:#fff
    style RAGAgent fill:#27ae60,stroke:#1e8449,stroke-width:2px,color:#fff
    style Port3000 fill:#e74c3c,stroke:#c0392b,stroke-width:2px,color:#fff
    style VectorDB fill:#9b59b6,stroke:#8e44ad,stroke-width:2px,color:#fff
```

## Key Components

| Component | Technology | Purpose |
|---|---|---|
| **Document Processor** | pypdf, python-docx, markdown | Multi-format document ingestion and text extraction |
| **Vector Database** | ChromaDB | Persistent storage and similarity search for embeddings |
| **Embedding Model** | sentence-transformers | Text vectorization using all-MiniLM-L6-v2 |
| **Retrieval Service** | Custom implementation | Context construction and relevance ranking |
| **RAG Agent** | FastAPI + A2A Protocol | Question answering with source attribution |
| **Agent Gateway** | agentgateway.dev | Centralized routing, auth, and observability |
| **LLM Backend** | Anthropic Claude | Context-aware response generation |

---

## Prerequisites

- Python 3.11+
- Agent Gateway (https://agentgateway.dev)
- Anthropic API key
- Documents to process (PDF, DOCX, TXT, or Markdown)

---

## Installation

### Part 1 — Install Dependencies and Setup

### Step 1: Install Python dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Run the setup script

```bash
python setup.py
```

This will:
- Create necessary directories (`data/documents`, `data/chroma_db`)
- Check if `.env` file exists and create a template if needed
- Verify that required dependencies are installed
- Create an example document for testing
- Check if Agent Gateway is installed

### Step 3: Configure environment variables

Edit the `.env` file and add your API keys:

```env
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...  # Optional
VECTOR_DB_TYPE=chromadb
CHROMA_PERSIST_DIRECTORY=./data/chroma_db
DOCUMENTS_PATH=./data/documents
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K=5
MAX_CONTEXT_LENGTH=4000
```

### Step 4: Install Agent Gateway

```bash
curl -sL https://agentgateway.dev/install | bash
# or with Docker:
docker pull ghcr.io/agentgateway/agentgateway:latest
```

Verify installation:
```bash
agentgateway --version
```

---

### Part 2 — Start the System

### Step 5: Start the RAG Agent

```bash
cd agents
uvicorn rag_agent:app --port 9998 --reload
```

You should see:
```
INFO:     Uvicorn running on http://0.0.0.0:9999
INFO:     Started reloader process
```

### Step 6: Start Agent Gateway

In a new terminal:

```bash
agentgateway -f config/config_minimal.yaml
```

You should see:
```
INFO agentgateway: Listening on 0.0.0.0:3000   # A2A / HTTP traffic
INFO agentgateway: Listening on 0.0.0.0:4000   # LLM gateway
INFO agentgateway: Admin UI at http://localhost:15000/ui/
```

Open the Admin UI at **http://localhost:15000/ui/** to inspect routes, traces, and logs.

---

### Part 3 — Usage Examples

### Example 1: Ingest Documents

First, place your documents in the `data/documents/` directory.

Then send a task to ingest them:

```bash
curl -X POST http://localhost:3000/tasks/send \
  -H "Content-Type: application/json" \
  -d '{
    "id": "ingest-001",
    "message": {
      "role": "user",
      "parts": [{"kind": "text", "text": "Ingest documents from ./data/documents"}]
    }
  }'
```

Expected response:
```json
{
  "id": "ingest-001",
  "status": {
    "state": "completed",
    "timestamp": "2026-06-09T15:30:00.000000"
  },
  "result": {
    "parts": [{
      "kind": "text",
      "text": "Successfully ingested 5 documents (42 chunks) from ./data/documents"
    }]
  }
}
```

### Example 2: Ask Questions

Now you can ask questions about your documents:

```bash
curl -X POST http://localhost:3000/tasks/send \
  -H "Content-Type: application/json" \
  -d '{
    "id": "query-001",
    "message": {
      "role": "user",
      "parts": [{"kind": "text", "text": "What are the main components of the system described in the documents?"}]
    }
  }'
```

The response will include:
- Answer based on retrieved context
- Source citations
- Number of documents and chunks used

### Example 3: Search Documents

To search without answering a specific question:

```bash
curl -X POST http://localhost:3000/tasks/send \
  -H "Content-Type: application/json" \
  -d '{
    "id": "search-001",
    "message": {
      "role": "user",
      "parts": [{"kind": "text", "text": "Search for machine learning algorithms, do not answer"}]
    }
  }'
```

## Agent Card

View the agent's capabilities:

```bash
curl http://localhost:3000/.well-known/agent.json
```

Response:
```json
{
  "name": "rag-agent",
  "description": "RAG (Retrieval-Augmented Generation) agent that answers questions using retrieved document context...",
  "version": "1.0.0",
  "url": "http://localhost:3000",
  "skills": [
    {
      "id": "answer_question",
      "name": "Answer questions with context"
    },
    {
      "id": "ingest_documents",
      "name": "Ingest documents"
    },
    {
      "id": "search_documents",
      "name": "Search documents"
    }
  ]
}
```

## Project Structure

```
rag-pipeline-vector-db/
├── agents/
│   ├── rag_agent.py              # Main A2A RAG agent
│   ├── vector_db_manager.py      # ChromaDB integration
│   ├── document_processor.py     # Document ingestion
│   └── retrieval_service.py      # Similarity search
├── config/
│   └── config_minimal.yaml       # Agent Gateway config
├── data/
│   ├── chroma_db/                # Vector database storage
│   └── documents/                # Source documents
├── .env                          # Environment variables
├── .gitignore
├── requirements.txt
└── README.md
```

## Configuration

### Vector Database

Configure in `.env`:
- `CHROMA_PERSIST_DIRECTORY`: Where to store the vector database
- `CHROMA_COLLECTION_NAME`: Name of the document collection

### Document Processing

Configure in `.env`:
- `CHUNK_SIZE`: Maximum characters per chunk (default: 1000)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 200)
- `DOCUMENTS_PATH`: Default directory for documents

### Retrieval

Configure in `.env`:
- `TOP_K`: Number of chunks to retrieve (default: 5)
- `MAX_CONTEXT_LENGTH`: Maximum context length (default: 4000)

## Advanced Usage

### Direct Agent Access (Without Gateway)

You can access the RAG agent directly without Agent Gateway:

```bash
# Start agent
uvicorn rag_agent:app --port 9998 --reload

# Direct call
curl -X POST http://localhost:9999/tasks/send \
  -H "Content-Type: application/json" \
  -d '{
    "id": "direct-001",
    "message": {
      "role": "user",
      "parts": [{"kind": "text", "text": "What is the main topic?"}]
    }
  }'
```

### Programmatic Usage

```python
from agents.vector_db_manager import get_vector_db
from agents.document_processor import get_document_processor
from agents.retrieval_service import get_retrieval_service

# Process documents
processor = get_document_processor()
docs = processor.process_directory("./data/documents")

# Add to vector DB
vector_db = get_vector_db()
texts, metadatas, ids = processor.prepare_for_vector_db(docs)
vector_db.add_documents(texts, metadatas, ids)

# Retrieve and answer
retrieval_service = get_retrieval_service()
result = retrieval_service.retrieve("your question here")
print(result.context)
```

## Monitoring

### Agent Gateway Admin UI

Access the Admin UI at **http://localhost:15000/ui/** to:
- View live traces
- Monitor request metrics
- Inspect routes and backends
- View audit logs

### Vector Database Stats

Check database statistics:

```python
from agents.vector_db_manager import get_vector_db

vector_db = get_vector_db()
stats = vector_db.get_collection_stats()
print(f"Documents: {stats['count']}")
```

## Troubleshooting

### No Documents Found

If you get "No documents found" errors:
1. Ensure documents are in the correct directory
2. Check file formats are supported (PDF, DOCX, TXT, MD)
3. Verify document permissions

### Embedding Errors

If you encounter embedding errors:
1. Ensure sentence-transformers is installed
2. Check internet connection (first run downloads the model)
3. Verify sufficient disk space for model cache

### Gateway Connection Issues

If Agent Gateway can't connect to the RAG agent:
1. Ensure the RAG agent is running on port 9998
2. Check firewall settings
3. Verify the configuration file paths

## Extensions

### Alternative Vector Databases

The system is designed to support alternative vector databases:
- **Pinecone**: Managed vector database service
- **Weaviate**: Open-source vector database
- **Qdrant**: High-performance vector search engine

To switch, modify `vector_db_manager.py` to use a different client.

### Custom Embedding Models

To use custom embedding models:
1. Install the desired model
2. Modify the embedding function in `vector_db_manager.py`
3. Update the `EMBEDDING_MODEL` environment variable

### Additional Document Types

To support more document types:
1. Add extractors to `document_processor.py`
2. Install required dependencies
3. Update the file extension mappings

## License

This project follows the same license as the reference research-agent-with-gateway-basics project.

## Acknowledgments

Built with:
- Agent Gateway (https://agentgateway.dev)
- ChromaDB (https://www.trychroma.com/)
- Sentence Transformers (https://www.sbert.net/)
- Anthropic Claude API