"""
Agent service main server.
FastAPI application exposing the /agent/answer endpoint.
"""

import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Optional

from fastapi import FastAPI, HTTPException, status
from langchain_openai import OpenAIEmbeddings

from .indexing import build_or_load_index
from .models import AgentRequest, AgentResponse
from .prompting import generate_answer
from .retrieval import retrieve_documents

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Global vector store
vectorstore = None
embeddings = None


def is_fake_llm_mode() -> bool:
    """Check if FAKE_LLM mode is enabled."""
    return os.getenv("FAKE_LLM", "false").lower() in ("true", "1", "yes")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    """Application lifespan handler - loads vector store at startup."""
    global vectorstore, embeddings
    
    logger.info("Agent service starting up...")
    
    if is_fake_llm_mode():
        logger.info("FAKE_LLM mode enabled - skipping embeddings initialization")
        # Create a minimal embeddings object for FAKE_LLM mode
        # In a real scenario, we might use a fake embeddings class
    else:
        try:
            logger.info("Initializing OpenAI embeddings...")
            embeddings = OpenAIEmbeddings()
            
            logger.info("Building or loading vector store...")
            vectorstore = build_or_load_index(embeddings)
            
            if vectorstore:
                logger.info("Vector store ready")
            else:
                logger.warning("No vector store available - document retrieval will be disabled")
        except Exception as e:
            logger.error(f"Error initializing agent: {e}")
            logger.warning("Agent will run without document retrieval")
    
    yield
    
    logger.info("Agent service shutting down...")


# Create FastAPI app
app = FastAPI(
    title="AICI Hybrid RAG Agent",
    description="AI Agent service for hybrid RAG using documents and objects",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health")
async def health_check():
    """Health check endpoint with detailed index status."""
    from .indexing import get_pdf_path, PDF_DIR
    from pathlib import Path
    
    # Count PDFs in directory
    pdf_count = 0
    pdf_dir = Path(PDF_DIR)
    if pdf_dir.exists():
        pdf_count = len(list(pdf_dir.glob("*.pdf")))
    
    # Get vectorstore stats
    chunk_count = 0
    if vectorstore is not None:
        try:
            # FAISS index has ntotal property
            chunk_count = vectorstore.index.ntotal if hasattr(vectorstore, 'index') else -1
        except Exception:
            chunk_count = -1
    
    return {
        "status": "healthy",
        "service": "agent",
        "vectorstore_loaded": vectorstore is not None,
        "pdf_count": pdf_count,
        "chunk_count": chunk_count,
        "indexed_ok": vectorstore is not None and chunk_count > 0,
        "fake_llm_mode": is_fake_llm_mode()
    }


@app.get("/")
async def root():
    """Root endpoint with service info."""
    return {
        "service": "AICI Hybrid RAG Agent",
        "version": "1.0.0",
        "vectorstore_loaded": vectorstore is not None,
        "fake_llm_mode": is_fake_llm_mode()
    }


@app.post("/agent/answer", response_model=AgentResponse)
async def answer_question(request: AgentRequest) -> AgentResponse:
    """
    Answer a question using hybrid RAG.
    
    Combines:
    1. Retrieved document chunks from PDF
    2. Ephemeral drawing objects from session
    
    Returns structured response with evidence from both sources.
    """
    logger.info(f"Received question: {request.question[:100]}...")
    logger.info(f"Session: {request.session_id}")
    
    try:
        # Retrieve relevant documents
        chunks = []
        if vectorstore is not None:
            chunks = retrieve_documents(
                vectorstore,
                request.question,
                top_k=5,
                use_mmr=True
            )
            logger.info(f"Retrieved {len(chunks)} document chunks")
        else:
            logger.warning("No vector store - skipping document retrieval")
        
        # Generate answer
        response = await generate_answer(
            question=request.question,
            chunks=chunks,
            objects_summary=request.objects_summary,
            objects_json=request.objects_json,
            use_fake_llm=is_fake_llm_mode()
        )
        
        # Add warning if no documents retrieved
        if not chunks and not response.warnings:
            response.warnings = []
        if not chunks:
            response.warnings.append("No document matches found - answer based on objects only")
        
        return response
    
    except Exception as e:
        logger.error(f"Error processing question: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post("/agent/index")
async def trigger_indexing():
    """
    Manually trigger PDF indexing.
    Use this to rebuild the vector store.
    """
    global vectorstore
    
    if is_fake_llm_mode():
        return {"status": "skipped", "message": "FAKE_LLM mode - no indexing needed"}
    
    try:
        logger.info("Triggering manual indexing...")
        vectorstore = build_or_load_index(embeddings)
        
        return {
            "status": "success",
            "vectorstore_loaded": vectorstore is not None
        }
    except Exception as e:
        logger.error(f"Error during indexing: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )
