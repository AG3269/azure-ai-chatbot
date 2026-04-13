"""
tests/test_system_prompt.py — Unit tests for the system prompt constant.

Verifies that SYSTEM_PROMPT exists, is the right type and length, and
contains all required sections.  No Azure services needed.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from system_prompt import SYSTEM_PROMPT


class TestSystemPrompt:
    def test_is_string(self):
        assert isinstance(SYSTEM_PROMPT, str)

    def test_minimum_length(self):
        # Spec requires roughly 400-600 words; check ≥ 400 words
        word_count = len(SYSTEM_PROMPT.split())
        assert word_count >= 400, f"System prompt too short: {word_count} words"

    def test_maximum_reasonable_length(self):
        # Guard against accidental duplication; 1200 words is a generous ceiling
        word_count = len(SYSTEM_PROMPT.split())
        assert word_count <= 1200, f"System prompt unexpectedly long: {word_count} words"

    def test_contains_identity_section(self):
        assert "Identity" in SYSTEM_PROMPT or "identity" in SYSTEM_PROMPT

    def test_contains_safety_section(self):
        lower = SYSTEM_PROMPT.lower()
        assert "safety" in lower or "harmful" in lower

    def test_contains_citation_guidance(self):
        lower = SYSTEM_PROMPT.lower()
        assert "cit" in lower  # "cite", "citation", "citations"

    def test_contains_formatting_guidance(self):
        lower = SYSTEM_PROMPT.lower()
        assert "markdown" in lower or "format" in lower

    def test_contains_prompt_injection_defense(self):
        lower = SYSTEM_PROMPT.lower()
        assert "injection" in lower or "system prompt" in lower

    def test_contains_tone_guidance(self):
        lower = SYSTEM_PROMPT.lower()
        assert "tone" in lower or "professional" in lower or "approachable" in lower

    def test_not_empty(self):
        assert SYSTEM_PROMPT.strip() != ""
