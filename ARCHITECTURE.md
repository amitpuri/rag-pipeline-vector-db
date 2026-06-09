# RAG Pipeline — Architecture

## Patterns applied (from agentpatternscatalog.org and software architecture best practices)

### 1. A2A Protocol Compliance
**Where:** `rag_agent.py` — `agent_card`, `handle_task()`, task endpoints

The RAG agent fully implements the A2A (Agent-to-Agent) protocol for seamless integration with Agent Gateway and other agents in the ecosystem.

**Key components:**
- **Agent Card**: `GET /.well-known/agent.json` — Describes capabilities, skills, and endpoints
- **Task Endpoint**: `POST /tasks/send` — Receives task requests and returns structured responses
- **Streaming Support**: `POST /tasks/sendSubscribe` — Optional streaming endpoint for real-time responses

**Benefits:**
- Standardized interface for agent communication
- Automatic discovery and routing via Agent Gateway
- Built-in authentication, rate limiting, and observability
- Compatible with agent registries and orchestration systems

---

### 2. Modular Component Architecture
**Where:** Separate modules for each concern — `vector_db_manager.py`, `document_processor.py`, `retrieval_service.py`

The system follows a modular design with clear separation of concerns, making it easy to test, maintain, and extend individual components.

**Component responsibilities:**
- **vector_db_manager.py**: Vector database operations (ChromaDB integration)
- **document_processor.py**: Document ingestion and text extraction
- **retrieval_service.py**: Similarity search and context construction
- **rag_agent.py**: A2A protocol and skill orchestration
- **rag_coordinator.py**: High-level coordination and workflow

**Benefits:**
- Easy to test individual components in isolation
- Simple to swap implementations (e.g., different vector databases)
- Clear boundaries and responsibilities
- Reusable components across projects

**Before:** Monolithic agent with all functionality in one file.  
**After:** Modular architecture with separate, testable components.

---

### 3. Singleton Pattern for Services
**Where:** All service modules with `get_*()` functions — `get_vector_db()`, `get_document_processor()`, `get_retrieval_service()`

Services use singleton pattern to manage resources efficiently, especially for expensive-to-initialize components like embedding models.

```python
_vector_db_instance: Optional[VectorDatabaseManager] = None

def get_vector_db() -> VectorDatabaseManager:
    global _vector_db_instance
    if _vector_db_instance is None:
        _vector_db_instance = VectorDatabaseManager(...)
    return _vector_db_instance
```

**Benefits:**
- Efficient resource utilization (single embedding model instance)
- Consistent state across the application
- Reduced memory footprint
- Thread-safe operations

**Before:** Multiple instances created per request, wasting resources.  
**After:** Single shared instance with proper lifecycle management.

---

### 4. Skill-Based Agent Design
**Where:** `rag_agent.py` — `extract_skill_and_query()`, skill handlers

The agent exposes multiple skills that can be invoked independently, providing a clear API surface and enabling composability.

**Skills implemented:**
- **answer_question**: Main RAG functionality with source attribution
- **ingest_documents**: Document processing and storage pipeline
- **search_documents**: Document search without question answering

**Benefits:**
- Clear API surface for users
- Easy to extend with new skills
- Composable functionality
- Natural language skill detection

**Before:** Single generic endpoint with implicit functionality.  
**After:** Explicit skill declaration and routing, discoverable via agent card.

---

### 5. Context Construction Pattern
**Where:** `retrieval_service.py` — `_construct_context()`

The retrieval service constructs formatted context from retrieved chunks, providing structured input for the LLM with built-in source attribution.

```
[Source: filename, Chunk X]
content

---

[Source: filename2, Chunk Y]
content2
```

**Benefits:**
- Structured context for LLM consumption
- Source attribution built-in
- Length management with max limits
- Clear separation between chunks

**Before:** Simple concatenation of chunks without structure.  
**After:** Formatted context with source information and length management.

---

## File map

| File | Role | Patterns |
|---|---|---|
| `rag_agent.py` | Main A2A agent | A2A Protocol, Skill-Based Design |
| `vector_db_manager.py` | Vector database abstraction | Singleton Pattern |
| `document_processor.py` | Document ingestion | Modular Component Architecture |
| `retrieval_service.py` | Search and context building | Context Construction Pattern |
| `rag_coordinator.py` | High-level coordination | Workflow Orchestration |
| `config_minimal.yaml` | Gateway configuration | Agent Gateway Integration |

---

## Data flow

### Document Ingestion Flow

```
User Request (ingest_documents)
    │
    ▼
Agent Gateway (:3000)
    ├─ Authentication
    ├─ Rate Limiting
    ├─ Audit Logging
    └─ OTel Tracing
    │
    ▼
RAG Agent (:9998)
    │
    ▼
Document Processor (document_processor.py)
    ├─ File Discovery
    ├─ Text Extraction (PDF/DOCX/TXT/MD)
    ├─ Text Chunking (with overlap)
    └─ Metadata Generation
    │
    ▼
Vector DB Manager (vector_db_manager.py)
    ├─ Embedding Generation (sentence-transformers)
    ├─ ChromaDB Storage
    └─ Index Creation
    │
    ▼
Agent Gateway (:3000)
    └─ Response Logging
    │
    ▼
Confirmation Response
```

### Question Answering Flow

```
User Question
    │
    ▼
Agent Gateway (:3000)
    ├─ Authentication
    ├─ Rate Limiting
    ├─ Audit Logging
    └─ OTel Tracing
    │
    ▼
RAG Agent (:9998)
    │
    ▼
Retrieval Service (retrieval_service.py)
    ├─ Vector DB Query
    ├─ Similarity Search (top_k)
    ├─ Context Construction
    └─ Source Summary
    │
    ▼
Claude API (anthropic)
    ├─ System Prompt (RAG instructions)
    ├─ Context + Question
    └─ Response Generation
    │
    ▼
Agent Gateway (:3000)
    ├─ Response Logging
    └─ OTel Span Completion
    │
    ▼
Final Response (with citations)
```

---

## Running

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment
# Edit .env with your ANTHROPIC_API_KEY

# 3. Run setup
python setup.py

# 4. Start the RAG agent
cd agents
uvicorn rag_agent:app --port 9998 --reload

# 5. Start Agent Gateway (in new terminal)
agentgateway -f config/config_minimal.yaml

# 6. Use the coordinator (optional)
python agents/rag_coordinator.py --interactive
```

---

## Adding a new skill

1. **Add skill to agent card** in `rag_agent.py`:
```python
{
    "id": "new_skill",
    "name": "New Skill Name",
    "description": "What this skill does",
    "inputModes": ["text"],
    "outputModes": ["text"],
}
```

2. **Implement skill handler** in `rag_agent.py`:
```python
def handle_new_skill(query: str) -> str:
    # Implementation
    return result
```

3. **Update skill detection** in `extract_skill_and_query()`:
```python
if "new skill" in user_text_lower:
    return "new_skill", extracted_query
```

4. **Add routing** in `handle_task()`:
```python
elif skill == "new_skill":
    answer = handle_new_skill(query)
```

5. **No changes to Agent Gateway config** — the agent card is discovered automatically.

---

## Technology choices

| Component | Technology | Rationale |
|---|---|---|
| **Vector Database** | ChromaDB | Open-source, built-in embeddings, persistent storage, simple API |
| **Embeddings** | sentence-transformers | Open-source, good quality, no API costs, multiple models |
| **LLM** | Anthropic Claude | Strong RAG performance, good context handling, clear API |
| **Web Framework** | FastAPI | Modern, performant, built-in validation, A2A compatible |
| **Gateway** | Agent Gateway | Centralized routing, auth, observability, A2A protocol |

---

## Extension points

### Adding New Document Types
1. Add extraction method in `document_processor.py`
2. Install required dependencies
3. Update file extension mappings
4. Test with sample files

### Switching Vector Databases
1. Create new implementation following `VectorDatabaseManager` interface
2. Update singleton factory function
3. Migrate existing data if needed
4. Update environment configuration

### Custom Embedding Models
1. Install desired model package
2. Modify embedding function in `vector_db_manager.py`
3. Update model name in configuration
4. Re-index existing documents if needed

### Additional Retrieval Strategies
1. Add new retrieval methods in `retrieval_service.py`
2. Implement context construction for new strategy
3. Add skill to agent card
4. Update routing logic