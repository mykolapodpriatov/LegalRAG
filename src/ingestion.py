import logging
import os
from typing import Protocol

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter


class DocumentParser(Protocol):
    def parse(self, data_dir: str) -> list:
        """Return documents from ``data_dir``. Each item exposes ``text``."""


class DirectoryDocumentParser:
    """The current loader: LlamaIndex's ``SimpleDirectoryReader``.

    This is the default behind :func:`load_documents`. Callers can pass
    another parser. unstructured and LlamaParse are not imported.
    """

    def parse(self, data_dir: str) -> list:
        """Load ``data_dir``.

        Behavior:
            * Missing path: the directory is created and ``[]`` is returned.
            * Path is a file: raises :class:`NotADirectoryError` with a clear
              message, instead of the opaque ``ValueError`` the reader would emit.
            * Empty directory: returns ``[]``, a valid empty corpus.
            * Non-empty directory the reader cannot parse: the underlying error
              is logged and re-raised, so a real parse failure is not reported
              as "No documents found".
        """
        if not os.path.exists(data_dir):
            os.makedirs(data_dir, exist_ok=True)
            return []

        if not os.path.isdir(data_dir):
            raise NotADirectoryError(
                f"data_dir must be a directory, but '{data_dir}' is a file."
            )

        # An empty directory is an expected empty corpus, not a failure.
        # Detecting it up front reserves the exception path for real parse errors.
        if not _directory_has_readable_files(data_dir):
            logging.info("No documents found in %s; treating as an empty corpus.", data_dir)
            return []

        try:
            reader = SimpleDirectoryReader(input_dir=data_dir, recursive=True)
            return reader.load_data()
        except ValueError as e:
            logging.error("Failed to parse documents in %s: %s", data_dir, e)
            raise


def _directory_has_readable_files(data_dir: str) -> bool:
    """Return True if ``data_dir`` holds at least one non-hidden file.

    Walks ``data_dir`` recursively while skipping hidden files and directories,
    mirroring ``SimpleDirectoryReader``'s default ``exclude_hidden=True``. This
    lets us recognise an empty corpus without invoking (and catching an error
    from) the reader.
    """
    for _root, dirs, files in os.walk(data_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        if any(not name.startswith(".") for name in files):
            return True
    return False


def load_documents(data_dir: str, parser=None):
    """Load documents from ``data_dir``.

    ``parser`` defaults to :class:`DirectoryDocumentParser`. A test double
    returns its own pages, and those pages are what later get indexed.
    """
    chosen = DirectoryDocumentParser() if parser is None else parser
    return chosen.parse(data_dir)


def chunk_documents(documents):
    """Chunk documents into overlapping nodes for indexing."""
    parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    nodes = parser.get_nodes_from_documents(documents)
    return nodes
