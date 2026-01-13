"""
Retrieval module.
Handles similarity search with MMR for diverse, relevant results.
"""

import logging
from typing import Optional

from langchain_community.vectorstores import FAISS

from .models import RetrievedChunk

logger = logging.getLogger(__name__)


def retrieve_documents(
    vectorstore: FAISS,
    query: str,
    top_k: int = 5,
    use_mmr: bool = True,
    fetch_k: int = 20
) -> list[RetrievedChunk]:
    """
    Retrieve relevant documents from the vector store.
    
    Args:
        vectorstore: FAISS vector store
        query: Search query
        top_k: Number of results to return
        use_mmr: Whether to use Maximal Marginal Relevance
        fetch_k: Number of candidates to fetch before MMR filtering
    
    Returns:
        List of RetrievedChunk objects with content and metadata
    """
    if vectorstore is None:
        logger.warning("No vector store available for retrieval")
        return []
    
    try:
        docs = []
        
        if use_mmr:
            # Use MMR for diverse results
            try:
                docs = vectorstore.max_marginal_relevance_search(
                    query,
                    k=top_k,
                    fetch_k=fetch_k,
                    lambda_mult=0.7  # Balance between relevance and diversity
                )
            except Exception as mmr_error:
                logger.warning(f"MMR search failed, falling back to similarity: {mmr_error}")
                docs = []
            
            # Fallback to regular similarity if MMR returns empty
            if not docs:
                logger.info("MMR returned empty, falling back to similarity search")
                docs = vectorstore.similarity_search(query, k=top_k)
        else:
            # Simple similarity search
            docs = vectorstore.similarity_search(query, k=top_k)
        
        chunks = []
        for doc in docs:
            chunk = RetrievedChunk(
                content=doc.page_content,
                section_title=doc.metadata.get("section_title"),
                page=doc.metadata.get("page"),
                metadata=doc.metadata
            )
            chunks.append(chunk)
        
        logger.info(f"Retrieved {len(chunks)} documents for query: {query[:50]}...")
        return chunks
    
    except Exception as e:
        logger.error(f"Error during retrieval: {e}")
        return []


def retrieve_with_scores(
    vectorstore: FAISS,
    query: str,
    top_k: int = 5
) -> list[RetrievedChunk]:
    """
    Retrieve documents with similarity scores.
    
    Args:
        vectorstore: FAISS vector store
        query: Search query
        top_k: Number of results to return
    
    Returns:
        List of RetrievedChunk objects with scores
    """
    if vectorstore is None:
        return []
    
    try:
        results = vectorstore.similarity_search_with_score(query, k=top_k)
        
        chunks = []
        for doc, score in results:
            chunk = RetrievedChunk(
                content=doc.page_content,
                section_title=doc.metadata.get("section_title"),
                page=doc.metadata.get("page"),
                score=float(score),
                metadata=doc.metadata
            )
            chunks.append(chunk)
        
        return chunks
    
    except Exception as e:
        logger.error(f"Error during scored retrieval: {e}")
        return []


def format_retrieved_context(chunks: list[RetrievedChunk]) -> str:
    """
    Format retrieved chunks into a context string for the LLM.
    """
    if not chunks:
        return "No relevant document sections found."
    
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        header = f"[Document {i}]"
        if chunk.section_title:
            header += f" Section: {chunk.section_title}"
        if chunk.page is not None:
            header += f" (Page {chunk.page + 1})"
        
        context_parts.append(f"{header}\n{chunk.content}")
    
    return "\n\n---\n\n".join(context_parts)
