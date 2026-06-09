"""
setup.py
--------
Setup script for RAG Pipeline with Vector Database.
Helps users get started quickly by creating necessary directories and configuration.
"""

import os
import sys
from pathlib import Path


def create_directories():
    """Create necessary directories for the project."""
    directories = [
        "data/documents",
        "data/chroma_db",
    ]
    
    for directory in directories:
        path = Path(directory)
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            print(f"[OK] Created directory: {directory}")
        else:
            print(f"[OK] Directory already exists: {directory}")


def check_env_file():
    """Check if .env file exists and contains necessary variables."""
    env_path = Path(".env")
    
    if not env_path.exists():
        print("[!] .env file not found. Creating template...")
        create_env_template()
    else:
        print("[OK] .env file found")
        check_env_variables(env_path)


def create_env_template():
    """Create a template .env file."""
    env_content = """# Anthropic API Key (required)
ANTHROPIC_API_KEY=your_anthropic_api_key_here

# OpenAI API Key (optional - for alternative embeddings)
OPENAI_API_KEY=your_openai_api_key_here

# Vector Database Configuration
VECTOR_DB_TYPE=chromadb
CHROMA_PERSIST_DIRECTORY=./data/chroma_db
CHROMA_COLLECTION_NAME=documents

# Document Processing
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
DOCUMENTS_PATH=./data/documents

# Retrieval Configuration
TOP_K=5
MAX_CONTEXT_LENGTH=4000
"""
    
    with open(".env", "w") as f:
        f.write(env_content)
    
    print("[OK] Created .env template. Please edit with your API keys.")


def check_env_variables(env_path):
    """Check if required environment variables are set."""
    required_vars = ["ANTHROPIC_API_KEY"]
    optional_vars = ["OPENAI_API_KEY"]
    
    with open(env_path, "r") as f:
        env_content = f.read()
    
    missing_required = []
    missing_optional = []
    
    for var in required_vars:
        if var not in env_content or "your_" + var.lower() in env_content:
            missing_required.append(var)
    
    for var in optional_vars:
        if var not in env_content or "your_" + var.lower() in env_content:
            missing_optional.append(var)
    
    if missing_required:
        print(f"[!] Missing required environment variables: {', '.join(missing_required)}")
        print("  Please edit .env and add your API keys.")
    
    if missing_optional:
        print(f"[i] Missing optional environment variables: {', '.join(missing_optional)}")
        print("  These are optional and can be added later if needed.")
    
    if not missing_required and not missing_optional:
        print("[OK] All environment variables configured")


def check_dependencies():
    """Check if required dependencies are installed."""
    required_packages = [
        "fastapi",
        "uvicorn", 
        "anthropic",
        "chromadb",
        "sentence-transformers",
        "pypdf",
        "python-docx",
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace("-", "_"))
            print(f"[OK] {package} is installed")
        except ImportError:
            missing_packages.append(package)
            print(f"[X] {package} is not installed")
    
    if missing_packages:
        print(f"\n[!] Missing packages: {', '.join(missing_packages)}")
        print("Install them with: pip install -r requirements.txt")
        return False
    
    return True


def check_agent_gateway():
    """Check if Agent Gateway is installed."""
    try:
        import subprocess
        result = subprocess.run(["agentgateway", "--version"], 
                              capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            print(f"[OK] Agent Gateway is installed (version: {result.stdout.strip()})")
            return True
        else:
            print("[X] Agent Gateway is not installed")
            print("Install it from: https://agentgateway.dev")
            return False
    except (subprocess.TimeoutExpired, FileNotFoundError):
        print("[X] Agent Gateway is not installed")
        print("Install it from: https://agentgateway.dev")
        return False


def create_example_document():
    """Create an example document for testing."""
    example_doc_path = Path("data/documents/example.txt")
    
    if example_doc_path.exists():
        print("[OK] Example document already exists")
        return
    
    example_content = """Example Document for RAG Pipeline Testing
================================================

This is an example document to test the RAG pipeline functionality.

## Overview

The RAG (Retrieval-Augmented Generation) pipeline combines:
1. Document processing and chunking
2. Vector embeddings for similarity search
3. Context-aware question answering

## Key Components

- Document Processor: Handles PDF, DOCX, TXT, and Markdown files
- Vector Database: ChromaDB for efficient similarity search
- Retrieval Service: Finds relevant document chunks
- RAG Agent: A2A-compliant agent with context-aware responses

## Usage

1. Place documents in the data/documents/ directory
2. Ingest documents using the RAG agent
3. Ask questions about your documents
4. Receive answers with source citations

## Technical Details

- Embeddings: sentence-transformers (all-MiniLM-L6-v2)
- Vector Database: ChromaDB with persistent storage
- LLM: Anthropic Claude for answer generation
- Protocol: A2A (Agent-to-Agent) via Agent Gateway

This example document can be used to test the ingestion and question-answering capabilities of the system.
"""
    
    with open(example_doc_path, "w") as f:
        f.write(example_content)
    
    print(f"[OK] Created example document: {example_doc_path}")


def main():
    """Main setup function."""
    print("=" * 60)
    print("RAG Pipeline with Vector Database - Setup")
    print("=" * 60)
    print()
    
    print("Step 1: Creating directories...")
    create_directories()
    print()
    
    print("Step 2: Checking environment configuration...")
    check_env_file()
    print()
    
    print("Step 3: Checking dependencies...")
    deps_installed = check_dependencies()
    print()
    
    print("Step 4: Checking Agent Gateway...")
    check_agent_gateway()
    print()
    
    print("Step 5: Creating example document...")
    create_example_document()
    print()
    
    print("=" * 60)
    print("Setup Summary")
    print("=" * 60)
    
    if deps_installed:
        print("[OK] All required dependencies are installed")
        print()
        print("Next steps:")
        print("1. Edit .env and add your ANTHROPIC_API_KEY")
        print("2. Start the RAG agent: cd agents && uvicorn rag_agent:app --port 9998 --reload")
        print("3. Start Agent Gateway: agentgateway -f config/config_minimal.yaml")
        print("4. Ingest documents and start asking questions!")
    else:
        print("[!] Please install missing dependencies first:")
        print("   pip install -r requirements.txt")
    
    print()
    print("For detailed instructions, see README.md")


if __name__ == "__main__":
    main()