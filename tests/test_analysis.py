"""Unit tests for independent sentiment and intent classification and fallbacks."""

from __future__ import annotations

from types import SimpleNamespace

from src.analysis import (
    analyze_query,
    analyze_query_rule_based,
    parse_embedded_analysis,
)
from src.rag import answer_question
from src.vector_store import VectorStoreManager, load_embedding_model


class FakeStructuredLLM:
    """Fake LLM implementing with_structured_output."""

    def __init__(self, payload: dict[str, str] | None = None, should_fail: bool = False) -> None:
        self._payload = payload or {}
        self._should_fail = should_fail

    def with_structured_output(self, schema):
        parent = self

        class _Runner:
            def invoke(self, messages):
                if parent._should_fail:
                    raise RuntimeError("Structured output unavailable")
                return schema.model_validate(parent._payload)

        return _Runner()


def test_rule_based_distinguishes_sentiment_and_intent() -> None:
    urgent_comp = analyze_query_rule_based(
        "Urgent: compare the PDF deployment notes versus the DOCX spec right now!"
    )
    assert urgent_comp.sentiment == "Urgent"
    assert urgent_comp.intent == "Comparison"
    assert urgent_comp.source == "fallback"

    positive_sum = analyze_query_rule_based("Thanks! Could you summarize the key takeaways?")
    assert positive_sum.sentiment == "Positive"
    assert positive_sum.intent == "Summarisation"

    negative_clarify = analyze_query_rule_based(
        "This is broken and confusing, can you clarify what you mean?"
    )
    assert negative_clarify.sentiment == "Negative"
    assert negative_clarify.intent == "Clarification"

    out_of_scope = analyze_query_rule_based("Tell me a joke about the weather today.")
    assert out_of_scope.sentiment == "Neutral"
    assert out_of_scope.intent == "Out-of-Scope"


def test_parse_embedded_analysis_valid_and_malformed() -> None:
    raw_valid = (
        "FAISS handles similarity search [Source 1].\n\n"
        '<query_analysis>{"sentiment": "Positive", "sentiment_reason": "Polite phrasing.", '
        '"intent": "Question", "intent_reason": "Asks how search works."}</query_analysis>'
    )
    answer, analysis = parse_embedded_analysis(raw_valid, "Thanks, how does search work?")
    assert answer == "FAISS handles similarity search [Source 1]."
    assert "<query_analysis>" not in answer
    assert analysis.sentiment == "Positive"
    assert analysis.intent == "Question"
    assert analysis.source == "llm"

    raw_malformed = (
        "Answer text [Source 1]. <query_analysis>{not valid json</query_analysis>"
    )
    clean_ans, fallback_analysis = parse_embedded_analysis(
        raw_malformed, "Urgent: summarize this ASAP"
    )
    assert clean_ans == "Answer text [Source 1]."
    assert fallback_analysis.sentiment == "Urgent"
    assert fallback_analysis.intent == "Summarisation"
    assert fallback_analysis.source == "fallback"


def test_analyze_query_structured_output_and_graceful_failure() -> None:
    llm_ok = FakeStructuredLLM(
        payload={
            "sentiment": "Urgent",
            "sentiment_reason": "Deadline language detected.",
            "intent": "Question",
            "intent_reason": "Seeks architecture details.",
        }
    )
    res = analyze_query("Need architecture details before deadline!", llm=llm_ok)
    assert res.sentiment == "Urgent"
    assert res.intent == "Question"
    assert res.source == "llm"

    llm_broken = FakeStructuredLLM(should_fail=True)
    res_fallback = analyze_query("Thanks for the helpful overview!", llm=llm_broken)
    assert res_fallback.sentiment == "Positive"
    assert res_fallback.intent == "Summarisation"
    assert res_fallback.source == "fallback"


def test_rag_pipeline_attaches_parsed_analysis_without_leaking_tag() -> None:
    store = VectorStoreManager(embedding_model=load_embedding_model())
    store.ingest_file("notes.txt", b"IntelliAssist uses FAISS for fast semantic retrieval.")

    class _FakeRAGLLM:
        def invoke(self, messages):
            return SimpleNamespace(
                content=(
                    "IntelliAssist uses FAISS for semantic retrieval [Source 1].\n"
                    '<query_analysis>{"sentiment": "Neutral", "sentiment_reason": "Direct question.", '
                    '"intent": "Question", "intent_reason": "Asks which vector DB is used."}</query_analysis>'
                )
            )

    resp = answer_question(
        "Which vector store does IntelliAssist use?",
        store=store,
        llm=_FakeRAGLLM(),
        min_score=0.2,
    )
    assert resp.answer == "IntelliAssist uses FAISS for semantic retrieval [Source 1]."
    assert resp.analysis is not None
    assert resp.analysis.sentiment == "Neutral"
    assert resp.analysis.intent == "Question"
    assert resp.analysis.source == "llm"
    assert len(resp.citations) == 1
