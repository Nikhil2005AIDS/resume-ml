"""
Unit Tests:
- test_preprocessing.py
- test_prediction.py
- test_api.py
"""

import os
import sys
import pytest

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from preprocessing import clean_text


class TestPreprocessing:
    """Tests for the preprocessing module."""

    def test_clean_text_lowercases(self):
        result = clean_text("Hello World PYTHON")
        assert "hello" in result
        assert "world" in result
        assert "python" in result

    def test_clean_text_removes_punctuation(self):
        result = clean_text("Hello, World! This is a test.")
        assert "," not in result
        assert "!" not in result
        assert "." not in result

    def test_clean_text_removes_stopwords(self):
        result = clean_text("I am a software developer and I work")
        tokens = result.split()
        stopwords_in_result = {"i", "am", "a", "and", "the", "is"} & set(tokens)
        assert len(stopwords_in_result) == 0, f"Found stopwords: {stopwords_in_result}"

    def test_clean_text_handles_empty(self):
        result = clean_text("")
        assert result == ""

    def test_clean_text_handles_none(self):
        result = clean_text(None)
        assert result == ""

    def test_clean_text_handles_html(self):
        result = clean_text("<div>Python developer</div>")
        assert "div" not in result
        assert "python" in result

    def test_clean_text_removes_urls(self):
        result = clean_text("Visit https://github.com/user for projects")
        assert "https" not in result
        assert "github" not in result

    def test_clean_text_removes_numbers(self):
        result = clean_text("5 years of experience with 3 projects")
        tokens = result.split()
        numbers = [t for t in tokens if t.isdigit()]
        assert len(numbers) == 0

    def test_clean_text_meaningful_content(self):
        result = clean_text("Experienced Python developer skilled in machine learning")
        assert "python" in result
        assert "developer" in result
        assert "machine" in result
        assert "learning" in result

    def test_clean_text_short_tokens_removed(self):
        result = clean_text("I use ML AI in my work")
        tokens = result.split()
        short = [t for t in tokens if len(t) <= 1]
        assert len(short) == 0
