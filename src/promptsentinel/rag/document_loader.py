"""Thin wrapper around LangChain for handling RAG-retrieved content.

Kept intentionally minimal for the MVP - just enough to normalize
retrieved content (however the RAG pipeline fetched it) into what
indirect_injection.py's scanner expects (plain strings), and back into
LangChain-native Documents if downstream code wants them (e.g. for
chunking/splitting with LangChain's text splitters later). Extend with
real LangChain loaders (web pages, PDFs, etc.) as the RAG pipeline grows -
this MVP assumes retrieval already happened and documents arrive as text.
"""

from __future__ import annotations

from langchain_core.documents import Document


def documents_from_texts(texts: list[str]) -> list[Document]:
    """Wraps raw retrieved strings as LangChain Documents."""
    return [Document(page_content=text) for text in texts]


def texts_from_documents(documents: list[Document]) -> list[str]:
    """Unwraps LangChain Documents back to plain strings for scanning."""
    return [doc.page_content for doc in documents]
