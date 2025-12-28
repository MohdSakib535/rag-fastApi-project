"""Tests for services"""

import pytest
from app.services.document_loader import DocumentLoader


def test_document_loader_initialization():
    """Test document loader initialization"""
    loader = DocumentLoader()
    assert loader is not None
    assert loader.text_splitter is not None


# Add more tests as needed

