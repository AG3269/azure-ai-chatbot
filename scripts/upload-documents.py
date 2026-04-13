#!/usr/bin/env python3
"""
scripts/upload-documents.py
Upload documents from a local directory to the Azure AI Search index,
generating embeddings for each chunk via Azure OpenAI.

Supported file types: .txt, .md, .pdf

Usage:
    python scripts/upload-documents.py <directory>
    python scripts/upload-documents.py ./docs --chunk-size 1000 --overlap 100

Prerequisites:
    - .env file written by post-deploy.sh (or environment variables set)
    - Python dependencies installed (pip install -r requirements.txt)
    - pypdf installed for PDF support (pip install pypdf)
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import logging
import os
import sys
from pathlib import Path
from typing import Iterator

# Ensure the src directory is on the path for config/settings import
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dotenv import load_dotenv

load_dotenv()

import tqdm
from azure.core.credentials import AzureKeyCredential
from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient
from openai import AzureOpenAI

from config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger(__name__)


# ── Text Extraction ───────────────────────────────────────────────────────────

def extract_text_from_file(path: Path) -> str:
    """
    Read plain text from a .txt, .md, or .pdf file.

    Args:
        path: Path to the file.

    Returns:
        Extracted text as a string.

    Raises:
        ValueError: For unsupported file extensions.
        ImportError: If pypdf is not installed and a .pdf is provided.
    """
    suffix = path.suffix.lower()

    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace")

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore
        except ImportError:
            raise ImportError(
                "pypdf is required to read PDF files. "
                "Install it with: pip install pypdf"
            )
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)

    raise ValueError(f"Unsupported file type: {suffix}")


# ── Chunking ──────────────────────────────────────────────────────────────────

def chunk_text(
    text: str, chunk_size: int = 1000, overlap: int = 100
) -> Iterator[str]:
    """
    Split text into overlapping chunks of approximately ``chunk_size`` characters.

    Overlapping windows ensure that context is not lost at chunk boundaries.

    Args:
        text: The full document text.
        chunk_size: Target character length per chunk.
        overlap: Number of characters shared between consecutive chunks.

    Yields:
        Non-empty text chunks.
    """
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            yield chunk
        start += chunk_size - overlap


# ── Embedding Generation ──────────────────────────────────────────────────────

def generate_embedding(client: AzureOpenAI, text: str) -> list[float]:
    """
    Generate a dense embedding vector for the given text.

    Args:
        client: Authenticated AzureOpenAI client.
        text: Input text to embed.

    Returns:
        List of floats representing the embedding.
    """
    response = client.embeddings.create(
        model=settings.azure_openai_embedding_deployment,
        input=text,
    )
    return response.data[0].embedding


# ── Document Upload ───────────────────────────────────────────────────────────

def make_document_id(source: str, chunk_index: int) -> str:
    """
    Create a deterministic, URL-safe document ID.

    Args:
        source: Source file name.
        chunk_index: Zero-based chunk index within the file.

    Returns:
        A hex digest string usable as an Azure Search document key.
    """
    raw = f"{source}::{chunk_index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:40]


def upload_documents(
    directory: Path,
    chunk_size: int,
    overlap: int,
) -> None:
    """
    Process all supported files in ``directory`` and upload them to the index.

    For each file:
    1. Extract text.
    2. Split into overlapping chunks.
    3. Generate an embedding for each chunk.
    4. Upload chunks to Azure AI Search in batches of 100.

    Args:
        directory: Directory containing source documents.
        chunk_size: Character length per chunk.
        overlap: Overlap between consecutive chunks.
    """
    credential = DefaultAzureCredential()

    # OpenAI client for embeddings
    def _get_token() -> str:
        return credential.get_token("https://cognitiveservices.azure.com/.default").token

    openai_client = AzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_version=settings.azure_openai_api_version,
        azure_ad_token_provider=_get_token,
    )

    # Search client for uploads — use API key when available, else RBAC
    search_cred: DefaultAzureCredential | AzureKeyCredential = (
        AzureKeyCredential(settings.azure_search_key)
        if settings.azure_search_key
        else credential
    )
    search_client = SearchClient(
        endpoint=settings.azure_search_endpoint,
        index_name=settings.azure_search_index_name,
        credential=search_cred,
    )

    # Collect all supported files
    supported_extensions = {".txt", ".md", ".pdf"}
    files = [
        f for f in sorted(directory.rglob("*"))
        if f.is_file() and f.suffix.lower() in supported_extensions
    ]

    if not files:
        logger.warning("No supported files found in %s", directory)
        return

    logger.info("Found %d file(s) to process.", len(files))

    all_docs: list[dict] = []
    total_chunks = 0

    with tqdm.tqdm(files, desc="Processing files", unit="file") as file_bar:
        for file_path in file_bar:
            file_bar.set_postfix(file=file_path.name)
            try:
                text = extract_text_from_file(file_path)
            except Exception as exc:
                logger.error("Failed to read %s: %s", file_path, exc)
                continue

            chunks = list(chunk_text(text, chunk_size=chunk_size, overlap=overlap))
            logger.info("  %s → %d chunks", file_path.name, len(chunks))

            for i, chunk in enumerate(
                tqdm.tqdm(chunks, desc=f"  {file_path.name}", unit="chunk", leave=False)
            ):
                try:
                    embedding = generate_embedding(openai_client, chunk)
                except Exception as exc:
                    logger.error(
                        "Embedding failed for chunk %d of %s: %s", i, file_path.name, exc
                    )
                    continue

                doc_id = make_document_id(file_path.name, i)
                all_docs.append(
                    {
                        "id": doc_id,
                        "content": chunk,
                        "title": file_path.stem,
                        "source": str(file_path.relative_to(directory)),
                        "content_vector": embedding,
                    }
                )
                total_chunks += 1

                # Upload in batches of 100 to avoid payload limits
                if len(all_docs) >= 100:
                    _flush_batch(search_client, all_docs)
                    all_docs.clear()

    # Upload any remaining documents
    if all_docs:
        _flush_batch(search_client, all_docs)

    logger.info("Upload complete. %d chunks indexed.", total_chunks)


def _flush_batch(search_client: SearchClient, docs: list[dict]) -> None:
    """
    Upload a batch of documents to the search index.

    Args:
        search_client: Authenticated SearchClient.
        docs: List of document dicts to upload.
    """
    try:
        result = search_client.upload_documents(documents=docs)
        failed = [r for r in result if not r.succeeded]
        if failed:
            logger.warning("%d documents failed to upload.", len(failed))
        else:
            logger.info("Uploaded batch of %d documents.", len(docs))
    except Exception as exc:
        logger.error("Batch upload failed: %s", exc, exc_info=True)
        raise


# ── Entry Point ───────────────────────────────────────────────────────────────

def main() -> None:
    """Parse arguments and run the upload pipeline."""
    parser = argparse.ArgumentParser(
        description="Upload documents to the Azure AI Search knowledge index."
    )
    parser.add_argument(
        "directory",
        type=Path,
        help="Directory containing .txt, .md, or .pdf files to upload.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
        help="Target character length per chunk (default: 1000).",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=100,
        help="Character overlap between consecutive chunks (default: 100).",
    )
    args = parser.parse_args()

    if not args.directory.is_dir():
        print(f"ERROR: '{args.directory}' is not a valid directory.", file=sys.stderr)
        sys.exit(1)

    upload_documents(
        directory=args.directory,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )


if __name__ == "__main__":
    main()
