"""
Tests for JSON output strictness.
Validates that agent returns valid JSON even when LLM returns fenced or malformed responses.
"""

import pytest
import sys
import os

# Add repo root path (AICI_Assignment)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agent.app.prompting import coerce_to_json_dict, parse_llm_response


class TestJSONCoercion:
    """Test robust JSON coercion from LLM responses."""

    def test_clean_json_passthrough(self):
        """Clean JSON should pass through unchanged."""
        clean_json = '{"answer": "Test answer", "doc_evidence": [], "object_evidence": [], "assumptions": [], "warnings": []}'
        result = coerce_to_json_dict(clean_json)
        
        assert result["answer"] == "Test answer"
        assert result["doc_evidence"] == []
        assert result["warnings"] == []

    def test_fenced_json_stripped(self):
        """JSON with ```json fences should be properly parsed."""
        fenced = '''```json
{
    "answer": "Fenced answer",
    "doc_evidence": [{"section_title": "Test", "snippet": "content"}],
    "object_evidence": [],
    "assumptions": [],
    "warnings": []
}
```'''
        result = coerce_to_json_dict(fenced)
        
        assert result["answer"] == "Fenced answer"
        assert len(result["doc_evidence"]) == 1
        assert result["doc_evidence"][0]["section_title"] == "Test"

    def test_fenced_without_json_label(self):
        """JSON with ``` fences (no json label) should be parsed."""
        fenced = '''```
{"answer": "No label", "doc_evidence": [], "object_evidence": [], "assumptions": [], "warnings": []}
```'''
        result = coerce_to_json_dict(fenced)
        assert result["answer"] == "No label"

    def test_json_with_extra_text_before(self):
        """JSON with text before should extract the JSON object."""
        messy = '''Here is my response:
{"answer": "Extracted", "doc_evidence": [], "object_evidence": [], "assumptions": [], "warnings": []}'''
        result = coerce_to_json_dict(messy)
        assert result["answer"] == "Extracted"

    def test_json_with_extra_text_after(self):
        """JSON with text after should extract the JSON object."""
        messy = '''{"answer": "Before text", "doc_evidence": [], "object_evidence": [], "assumptions": [], "warnings": []}
I hope this helps!'''
        result = coerce_to_json_dict(messy)
        assert result["answer"] == "Before text"

    def test_missing_keys_filled_with_defaults(self):
        """Missing required keys should be filled with defaults."""
        partial = '{"answer": "Partial response"}'
        result = coerce_to_json_dict(partial)
        
        assert result["answer"] == "Partial response"
        assert result["doc_evidence"] == []
        assert result["object_evidence"] == []
        assert result["assumptions"] == []
        assert result["warnings"] == []

    def test_dict_passthrough(self):
        """Dict input should pass through with defaults filled."""
        data = {"answer": "Direct dict"}
        result = coerce_to_json_dict(data)
        
        assert result["answer"] == "Direct dict"
        assert "doc_evidence" in result

    def test_completely_invalid_becomes_fallback(self):
        """Completely invalid text becomes fallback with warning."""
        invalid = "This is just plain text with no JSON at all."
        result = coerce_to_json_dict(invalid)
        
        assert result["answer"] == invalid
        assert len(result["warnings"]) > 0
        assert "not in expected JSON format" in result["warnings"][0]

    def test_parse_llm_response_returns_agent_response(self):
        """parse_llm_response should return AgentResponse object."""
        fenced = '''```json
{
    "answer": "Test",
    "doc_evidence": [{"section_title": "A", "snippet": "B"}],
    "object_evidence": [{"fact": "C"}],
    "assumptions": ["D"],
    "warnings": ["E"]
}
```'''
        response = parse_llm_response(fenced)
        
        assert response.answer == "Test"
        assert len(response.doc_evidence) == 1
        assert response.doc_evidence[0].section_title == "A"
        assert len(response.object_evidence) == 1
        assert response.object_evidence[0].fact == "C"
        assert "D" in response.assumptions
        assert "E" in response.warnings

    def test_nested_json_extraction(self):
        """Should handle nested JSON objects."""
        nested = '''{"answer": "Nested", "doc_evidence": [{"section_title": "Nested Section", "snippet": "Some {text} here"}], "object_evidence": [], "assumptions": [], "warnings": []}'''
        result = coerce_to_json_dict(nested)
        
        assert result["answer"] == "Nested"
        assert result["doc_evidence"][0]["snippet"] == "Some {text} here"
