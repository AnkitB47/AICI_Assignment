"""
PDF indexing module.
Handles loading, chunking, and embedding PDFs into FAISS vector store.
"""

import logging
import os
from pathlib import Path
from typing import Optional

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

logger = logging.getLogger(__name__)

# Paths
PDF_DIR = os.getenv("PDF_DIR", "/app/data/pdfs")
VECTORSTORE_DIR = os.getenv("VECTORSTORE_DIR", "/app/data/vectorstore")


def get_pdf_path() -> Optional[str]:
    """Find the PDF file to index."""
    pdf_dir = Path(PDF_DIR)
    
    if not pdf_dir.exists():
        logger.warning(f"PDF directory does not exist: {PDF_DIR}")
        return None
    
    # Look for specific file first
    target_name = "permitted_development_rights"
    for pdf_file in pdf_dir.glob("*.pdf"):
        if target_name in pdf_file.name.lower().replace(" ", "_").replace("-", "_"):
            return str(pdf_file)
    
    # Fall back to any PDF
    pdf_files = list(pdf_dir.glob("*.pdf"))
    if pdf_files:
        logger.info(f"Using first PDF found: {pdf_files[0]}")
        return str(pdf_files[0])
    
    logger.warning(f"No PDF files found in {PDF_DIR}")
    return None


def extract_section_title(text: str) -> str:
    """
    Extract section title from chunk text.
    Looks for patterns like 'Class A', 'A.1', 'Conditions', etc.
    """
    import re
    
    # Try to find Class headers
    class_match = re.search(r'(Class\s+[A-Z](?:\.[0-9]+)?)', text[:200], re.IGNORECASE)
    if class_match:
        return class_match.group(1)
    
    # Try to find section headers
    section_match = re.search(r'^([A-Z][^.!?\n]{5,50})', text.strip())
    if section_match:
        return section_match.group(1).strip()
    
    # Default
    return "General Section"


def load_and_chunk_pdf(pdf_path: str) -> list:
    """
    Load PDF and split into meaningful chunks.
    Preserves metadata like section titles, class references, and page numbers.
    """
    logger.info(f"Loading PDF: {pdf_path}")
    
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    
    logger.info(f"Loaded {len(pages)} pages from PDF")
    
    # Configure text splitter for legal documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,  # ~800-1200 tokens
        chunk_overlap=150,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator=True
    )
    
    chunks = []
    for page in pages:
        page_chunks = text_splitter.split_text(page.page_content)
        
        for chunk_text in page_chunks:
            if len(chunk_text.strip()) < 50:
                continue  # Skip very short chunks
            
            section_title = extract_section_title(chunk_text)
            
            chunk_doc = {
                "content": chunk_text,
                "metadata": {
                    "source": pdf_path,
                    "page": page.metadata.get("page", 0),
                    "section_title": section_title
                }
            }
            chunks.append(chunk_doc)
    
    logger.info(f"Created {len(chunks)} chunks from PDF")
    return chunks


def create_vectorstore(chunks: list, embeddings) -> FAISS:
    """Create FAISS vector store from chunks."""
    from langchain.schema import Document
    
    documents = [
        Document(
            page_content=chunk["content"],
            metadata=chunk["metadata"]
        )
        for chunk in chunks
    ]
    
    logger.info(f"Creating FAISS index with {len(documents)} documents...")
    vectorstore = FAISS.from_documents(documents, embeddings)
    logger.info("FAISS index created successfully")
    
    return vectorstore


def save_vectorstore(vectorstore: FAISS, path: str):
    """Save FAISS vector store to disk."""
    Path(path).mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(path)
    logger.info(f"Vector store saved to {path}")


def load_vectorstore(path: str, embeddings) -> Optional[FAISS]:
    """Load FAISS vector store from disk."""
    index_path = Path(path) / "index.faiss"
    
    if not index_path.exists():
        logger.info(f"No existing vector store at {path}")
        return None
    
    try:
        vectorstore = FAISS.load_local(
            path, 
            embeddings,
            allow_dangerous_deserialization=True
        )
        logger.info(f"Loaded vector store from {path}")
        return vectorstore
    except Exception as e:
        logger.error(f"Error loading vector store: {e}")
        return None


def build_or_load_index(embeddings) -> Optional[FAISS]:
    """
    Build index from PDF or load existing index.
    Returns the FAISS vector store.
    """
    # Try to load existing index
    vectorstore = load_vectorstore(VECTORSTORE_DIR, embeddings)
    if vectorstore is not None:
        return vectorstore
    
    # Build new index from PDF
    pdf_path = get_pdf_path()
    if pdf_path is None:
        logger.error("No PDF found for indexing")
        return None
    
    chunks = load_and_chunk_pdf(pdf_path)
    if not chunks:
        logger.error("No chunks created from PDF")
        return None
    
    vectorstore = create_vectorstore(chunks, embeddings)
    save_vectorstore(vectorstore, VECTORSTORE_DIR)
    
    return vectorstore
