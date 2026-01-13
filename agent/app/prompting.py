"""
Prompting module.
Handles prompt construction and LLM chain for hybrid RAG.
"""

import json
import logging
import os
from typing import Any, Optional

from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from .models import AgentResponse, DocEvidence, ObjectEvidence, RetrievedChunk

logger = logging.getLogger(__name__)

# Maximum length for raw JSON in prompt (to avoid token limits)
MAX_JSON_LENGTH = 4000

SYSTEM_PROMPT = """You are an expert assistant for analyzing planning permission documents and drawing objects.
You have access to two sources of information:

1. **Document Knowledge**: Excerpts from "Permitted Development Rights" legal document
2. **Drawing Objects**: Session-specific JSON objects representing CAD/drawing elements

Your task is to answer questions by reasoning over BOTH sources when relevant.

IMPORTANT RULES:
- Always cite specific document sections when using document knowledge
- Always reference specific objects or derived facts when using drawing data
- If you cannot find relevant information in one source, explicitly state this
- Make assumptions explicit and flag any warnings
- If the question cannot be fully answered, explain what additional information would be needed

FORMAT YOUR RESPONSE AS JSON with these fields:
- answer: Your complete answer (string)
- doc_evidence: Array of {section_title, snippet} from documents used
- object_evidence: Array of {fact} derived from objects
- assumptions: Array of assumptions made (strings)
- warnings: Array of warnings or caveats (strings)
"""

USER_PROMPT_TEMPLATE = """## Question
{question}

## Retrieved Document Sections
{document_context}

## Drawing Objects Summary
{objects_summary}

## Raw Drawing Objects (JSON)
```json
{objects_json}
```

Please analyze both sources and provide your answer in the specified JSON format."""


def format_objects_summary(summary: Optional[dict[str, Any]]) -> str:
    """Format the objects summary for the prompt."""
    if not summary or summary.get("total_count", 0) == 0:
        return "No drawing objects provided in this session."
    
    parts = []
    parts.append(f"Total objects: {summary.get('total_count', 0)}")
    
    if summary.get("counts_by_type"):
        types_str = ", ".join(f"{k}: {v}" for k, v in summary["counts_by_type"].items())
        parts.append(f"By type: {types_str}")
    
    if summary.get("counts_by_layer"):
        layers_str = ", ".join(f"{k}: {v}" for k, v in summary["counts_by_layer"].items())
        parts.append(f"By layer: {layers_str}")
    
    if summary.get("unique_layers"):
        parts.append(f"Layers: {', '.join(summary['unique_layers'])}")
    
    if summary.get("layer_bounding_boxes"):
        for layer, bbox in summary["layer_bounding_boxes"].items():
            parts.append(
                f"  {layer} bounds: ({bbox['min_x']:.1f}, {bbox['min_y']:.1f}) to "
                f"({bbox['max_x']:.1f}, {bbox['max_y']:.1f})"
            )
    
    if summary.get("plot_boundary"):
        pb = summary["plot_boundary"]
        pb_info = f"Plot Boundary detected: {pb['num_points']} points"
        if pb.get("is_closed"):
            pb_info += ", closed polygon"
        if pb.get("area"):
            pb_info += f", area: {pb['area']:.2f} sq units"
        parts.append(pb_info)
    
    if summary.get("polyline_details"):
        closed_count = sum(1 for p in summary["polyline_details"] if p.get("is_closed"))
        parts.append(f"Polylines: {len(summary['polyline_details'])} total, {closed_count} closed")
    
    return "\n".join(parts)


def truncate_json(json_str: str, max_length: int = MAX_JSON_LENGTH) -> str:
    """Truncate JSON if too long, with a note."""
    if len(json_str) <= max_length:
        return json_str
    
    truncated = json_str[:max_length]
    return truncated + f"\n... [TRUNCATED - original length: {len(json_str)} chars]"


def build_prompt(
    question: str,
    document_context: str,
    objects_summary: Optional[dict[str, Any]],
    objects_json: str
) -> list[dict[str, str]]:
    """Build the prompt messages for the LLM."""
    formatted_summary = format_objects_summary(objects_summary)
    truncated_json = truncate_json(objects_json)
    
    user_content = USER_PROMPT_TEMPLATE.format(
        question=question,
        document_context=document_context,
        objects_summary=formatted_summary,
        objects_json=truncated_json
    )
    
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content}
    ]


def coerce_to_json_dict(response: Any) -> dict:
    """
    Robustly coerce LLM response to a valid JSON dictionary.
    
    Handles:
    - Already a dict -> return as-is
    - String with ```json ... ``` fences -> strip and parse
    - String with raw JSON -> parse
    - Malformed -> extract first {...} block via regex
    
    Always returns a dict with required keys filled with defaults.
    """
    import re
    
    required_keys = {
        "answer": "",
        "doc_evidence": [],
        "object_evidence": [],
        "assumptions": [],
        "warnings": []
    }
    
    # If already a dict, validate and return
    if isinstance(response, dict):
        for key, default in required_keys.items():
            if key not in response:
                response[key] = default
        return response
    
    # Convert to string if needed
    if not isinstance(response, str):
        response = str(response)
    
    text = response.strip()
    
    # Strip markdown code fences: ```json ... ``` or ``` ... ```
    fence_pattern = r'^```(?:json)?\s*\n?(.*?)\n?```$'
    fence_match = re.match(fence_pattern, text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()
    
    # Also handle inline fences
    if text.startswith('```'):
        lines = text.split('\n')
        if lines[0].strip() in ('```', '```json'):
            lines = lines[1:]
        if lines and lines[-1].strip() == '```':
            lines = lines[:-1]
        text = '\n'.join(lines).strip()
    
    # Try direct JSON parse
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            for key, default in required_keys.items():
                if key not in data:
                    data[key] = default
            return data
    except json.JSONDecodeError:
        pass
    
    # Try to extract first {...} JSON object via regex
    json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group(0))
            if isinstance(data, dict):
                for key, default in required_keys.items():
                    if key not in data:
                        data[key] = default
                return data
        except json.JSONDecodeError:
            pass
    
    # Last resort: find outermost braces
    first_brace = text.find('{')
    last_brace = text.rfind('}')
    if first_brace != -1 and last_brace > first_brace:
        try:
            data = json.loads(text[first_brace:last_brace + 1])
            if isinstance(data, dict):
                for key, default in required_keys.items():
                    if key not in data:
                        data[key] = default
                return data
        except json.JSONDecodeError:
            pass
    
    # Complete fallback: return default structure with original text as answer
    logger.warning("Could not parse response as JSON, using fallback")
    return {
        "answer": response,
        "doc_evidence": [],
        "object_evidence": [],
        "assumptions": [],
        "warnings": ["Response was not in expected JSON format - raw text preserved"]
    }


def parse_llm_response(response_text: str) -> AgentResponse:
    """Parse the LLM response into structured AgentResponse format."""
    data = coerce_to_json_dict(response_text)
    
    try:
        return AgentResponse(
            answer=data.get("answer", response_text),
            doc_evidence=[
                DocEvidence(**e) if isinstance(e, dict) else DocEvidence(section_title="", snippet=str(e))
                for e in data.get("doc_evidence", [])
            ],
            object_evidence=[
                ObjectEvidence(**e) if isinstance(e, dict) else ObjectEvidence(fact=str(e))
                for e in data.get("object_evidence", [])
            ],
            assumptions=data.get("assumptions", []),
            warnings=data.get("warnings", [])
        )
    except Exception as e:
        logger.warning(f"Error constructing AgentResponse: {e}")
        return AgentResponse(
            answer=data.get("answer", response_text),
            warnings=[f"Error parsing response structure: {str(e)}"]
        )


def create_fake_response(
    question: str,
    chunks: list[RetrievedChunk],
    objects_summary: Optional[dict[str, Any]]
) -> AgentResponse:
    """
    Create a deterministic fake response for testing.
    Used when FAKE_LLM=true to avoid external API calls.
    """
    doc_evidence = []
    if chunks:
        for chunk in chunks[:2]:
            doc_evidence.append(DocEvidence(
                section_title=chunk.section_title or "Retrieved Section",
                snippet=chunk.content[:200] + "..."
            ))
    
    object_evidence = []
    if objects_summary and objects_summary.get("total_count", 0) > 0:
        object_evidence.append(ObjectEvidence(
            fact=f"Found {objects_summary['total_count']} objects in the session"
        ))
        if objects_summary.get("counts_by_layer"):
            for layer, count in objects_summary["counts_by_layer"].items():
                object_evidence.append(ObjectEvidence(
                    fact=f"Layer '{layer}' contains {count} object(s)"
                ))
    
    answer_parts = [f"[FAKE_LLM Response to: {question}]"]
    
    if doc_evidence:
        answer_parts.append(f"\nFrom Documents: Found {len(chunks)} relevant sections.")
    else:
        answer_parts.append("\nFrom Documents: No relevant sections found.")
    
    if object_evidence:
        answer_parts.append(f"\nFrom Objects: {format_objects_summary(objects_summary)}")
    else:
        answer_parts.append("\nFrom Objects: No objects in session.")
    
    return AgentResponse(
        answer="\n".join(answer_parts),
        doc_evidence=doc_evidence,
        object_evidence=object_evidence,
        assumptions=["This is a FAKE_LLM response for testing"],
        warnings=["FAKE_LLM mode is enabled - no real LLM was called"]
    )


async def generate_answer(
    question: str,
    chunks: list[RetrievedChunk],
    objects_summary: Optional[dict[str, Any]],
    objects_json: str,
    use_fake_llm: bool = False
) -> AgentResponse:
    """
    Generate an answer using the LLM.
    
    Args:
        question: User's question
        chunks: Retrieved document chunks
        objects_summary: Pre-computed summary of objects
        objects_json: Raw JSON string of objects
        use_fake_llm: Whether to use fake LLM for testing
    
    Returns:
        AgentResponse with answer and evidence
    """
    if use_fake_llm:
        logger.info("Using FAKE_LLM mode")
        return create_fake_response(question, chunks, objects_summary)
    
    # Format document context
    from .retrieval import format_retrieved_context
    document_context = format_retrieved_context(chunks)
    
    # Build prompt
    messages = build_prompt(question, document_context, objects_summary, objects_json)
    
    # Create LLM
    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0.1,
        seed=42  # For reproducibility
    )
    
    try:
        # Call LLM
        response = await llm.ainvoke(messages)
        response_text = response.content
        
        logger.info(f"LLM response length: {len(response_text)}")
        
        # Parse response
        result = parse_llm_response(response_text)
        
        # Add retrieval metadata
        result.retrieval_metadata = {
            "chunks_retrieved": len(chunks),
            "chunk_titles": [c.section_title for c in chunks if c.section_title]
        }
        
        return result
    
    except Exception as e:
        logger.error(f"Error calling LLM: {e}")
        return AgentResponse(
            answer=f"Error generating answer: {str(e)}",
            warnings=[f"LLM call failed: {str(e)}"]
        )
