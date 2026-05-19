"""
ingestion/document_loader.py
─────────────────────────────
Loads documents from various file types (PDF, TXT, DOCX, MD, web URLs)
and returns a list of LangChain Document objects, ready for splitting.
"""

import os
from pathlib import Path
from typing import Union
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    UnstructuredMarkdownLoader,
    WebBaseLoader,
    DirectoryLoader,
)
from utils.logger import logger


SUPPORTED_EXTENSIONS = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".docx": Docx2txtLoader,
    ".md": UnstructuredMarkdownLoader,
}


def load_file(file_path: Union[str, Path]) -> list[Document]:
    """
    Load a single file into LangChain Documents.
    Dispatches to the correct loader based on file extension.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()
    loader_cls = SUPPORTED_EXTENSIONS.get(ext)

    if loader_cls is None:
        logger.warning(f"Unsupported file type: {ext} — skipping {path.name}")
        return []

    logger.info(f"Loading file: {path.name} (type={ext})")
    try:
        loader = loader_cls(str(path))
        docs = loader.load()
        # Attach source metadata
        for doc in docs:
            doc.metadata.setdefault("source", str(path))
            doc.metadata.setdefault("file_name", path.name)
            doc.metadata.setdefault("file_type", ext)
        logger.success(f"  Loaded {len(docs)} page(s) from {path.name}")
        return docs
    except Exception as e:
        logger.error(f"Failed to load {path.name}: {e}")
        return []


def load_directory(directory: Union[str, Path], glob: str = "**/*") -> list[Document]:
    """
    Recursively load all supported files from a directory.
    """
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise NotADirectoryError(f"Not a directory: {dir_path}")

    all_docs: list[Document] = []
    for ext in SUPPORTED_EXTENSIONS:
        pattern = f"**/*{ext}"
        for file_path in dir_path.glob(pattern):
            docs = load_file(file_path)
            all_docs.extend(docs)

    logger.info(f"Total documents loaded from directory: {len(all_docs)}")
    return all_docs


def load_urls(urls: list[str]) -> list[Document]:
    """
    Load web pages from a list of URLs using WebBaseLoader.
    """
    logger.info(f"Loading {len(urls)} URL(s)...")
    docs: list[Document] = []
    for url in urls:
        try:
            loader = WebBaseLoader(url)
            loaded = loader.load()
            for doc in loaded:
                doc.metadata["source"] = url
                doc.metadata["file_type"] = "web"
            docs.extend(loaded)
            logger.success(f"  Loaded URL: {url}")
        except Exception as e:
            logger.error(f"  Failed to load URL {url}: {e}")
    return docs
