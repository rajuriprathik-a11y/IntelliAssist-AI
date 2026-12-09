"""Sentiment and intent analysis for user queries with structured LLM parsing and fallback."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from src.llm_client import invoke_chat_model
from src.schemas import IntentLabel, QueryAnalysis, SentimentLabel

_ANALYSIS_TAG_RE = re.compile(
    r"<query_analysis>\s*(.*?)\s*</query_analysis>",
    re.DOTALL | re.IGNORECASE,
)

_ANALYSIS_SYSTEM_PROMPT = """Analyze the user's message along two independent dimensions:
1. Sentiment (emotional tone of the message): Positive, Neutral, Negative, or Urgent.
2. Intent (what the user wants to accomplish): Question, Summarisation, Comparison, Clarification, or Out-of-Scope.

Do not confuse sentiment with intent.
Return valid JSON matching:
{"sentiment": "...", "sentiment_reason": "short 1-sentence reason", "intent": "...", "intent_reason": "short 1-sentence reason"}"""


class _QueryAnalysisPayload(BaseModel):
    """Validation model for LLM-generated sentiment and intent JSON."""

    sentiment: SentimentLabel
    sentiment_reason: str
    intent: IntentLabel
    intent_reason: str


def analyze_query_rule_based(query: str) -> QueryAnalysis:
    """Deterministic fallback classifying sentiment and intent independently."""
    text = query.strip()
    lower = text.lower()

    # 1. Sentiment (tone / urgency)
    if any(
        kw in lower
        for kw in ("urgent", "asap", "immediately", "critical", "emergency", "right now", "deadline")
    ):
        sentiment: SentimentLabel = "Urgent"
        sentiment_reason = "Message uses time-sensitive or urgent phrasing."
    elif any(
        kw in lower
        for kw in (
            "error",
            "broken",
            "wrong",
            "fail",
            "failed",
            "issue",
            "problem",
            "frustrated",
            "doesn't work",
            "can't",
            "cannot",
            "bad",
        )
    ):
        sentiment = "Negative"
        sentiment_reason = "Message expresses difficulty, an issue, or dissatisfaction."
    elif any(
        kw in lower
        for kw in ("thank", "great", "awesome", "helpful", "good", "excellent", "perfect", "love")
    ):
        sentiment = "Positive"
        sentiment_reason = "Message expresses appreciation or positive tone."
    else:
        sentiment = "Neutral"
        sentiment_reason = "Message is phrased in a matter-of-fact, informational tone."

    # 2. Intent (user goal)
    if any(
        kw in lower
        for kw in ("summarize", "summarise", "summary", "overview", "tldr", "tl;dr", "key points", "takeaways")
    ):
        intent: IntentLabel = "Summarisation"
        intent_reason = "User is requesting a condensed summary or key takeaways."
    elif any(
        kw in lower
        for kw in ("compare", "comparison", "difference", "differences", "versus", " vs ", "contrast")
    ):
        intent = "Comparison"
        intent_reason = "User wants to compare or contrast multiple concepts or documents."
    elif any(
        kw in lower
        for kw in (
            "clarify",
            "explain more",
            "what do you mean",
            "elaborate",
            "rephrase",
            "didn't understand",
            "follow up",
            "in other words",
        )
    ):
        intent = "Clarification"
        intent_reason = "User is asking for clarification or further explanation."
    elif any(
        kw in lower
        for kw in ("weather", "joke", "stock price", "recipe", "horoscope", "sports score")
    ):
        intent = "Out-of-Scope"
        intent_reason = "Query appears unrelated to uploaded document analysis."
    else:
        intent = "Question"
        intent_reason = "User is seeking factual information from the uploaded documents."

    return QueryAnalysis(
        sentiment=sentiment,
        sentiment_reason=sentiment_reason,
        intent=intent,
        intent_reason=intent_reason,
        source="fallback",
    )


def _validate_payload(raw_json: str) -> QueryAnalysis | None:
    """Parse and validate a JSON string into QueryAnalysis, returning None on failure."""
    cleaned = raw_json.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        data = json.loads(cleaned)
        payload = _QueryAnalysisPayload.model_validate(data)
        return QueryAnalysis(
            sentiment=payload.sentiment,
            sentiment_reason=payload.sentiment_reason.strip() or "Classified from query tone.",
            intent=payload.intent,
            intent_reason=payload.intent_reason.strip() or "Classified from query goal.",
            source="llm",
        )
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError):
        return None


def parse_embedded_analysis(raw_text: str, fallback_query: str) -> tuple[str, QueryAnalysis]:
    """Strip an embedded <query_analysis> block from an LLM answer and validate it."""
    match = _ANALYSIS_TAG_RE.search(raw_text)
    if not match:
        return raw_text.strip(), analyze_query_rule_based(fallback_query)

    cleaned_answer = (raw_text[: match.start()] + raw_text[match.end() :]).strip()
    parsed = _validate_payload(match.group(1))
    if parsed is None:
        return cleaned_answer, analyze_query_rule_based(fallback_query)
    return cleaned_answer, parsed


def analyze_query(query: str, llm: Any | None = None) -> QueryAnalysis:
    """Classify user query sentiment and intent using structured LLM output with safe fallback."""
    cleaned = query.strip()
    if not cleaned:
        return analyze_query_rule_based("")
    if llm is None:
        return analyze_query_rule_based(cleaned)

    try:
        if hasattr(llm, "with_structured_output"):
            structured_llm = llm.with_structured_output(_QueryAnalysisPayload)
            result = structured_llm.invoke(
                [
                    SystemMessage(content=_ANALYSIS_SYSTEM_PROMPT),
                    HumanMessage(content=f"User message: {cleaned}"),
                ]
            )
            if isinstance(result, _QueryAnalysisPayload):
                return QueryAnalysis(
                    sentiment=result.sentiment,
                    sentiment_reason=result.sentiment_reason.strip() or "Classified from query tone.",
                    intent=result.intent,
                    intent_reason=result.intent_reason.strip() or "Classified from query goal.",
                    source="llm",
                )
            if isinstance(result, dict):
                payload = _QueryAnalysisPayload.model_validate(result)
                return QueryAnalysis(
                    sentiment=payload.sentiment,
                    sentiment_reason=payload.sentiment_reason.strip() or "Classified from query tone.",
                    intent=payload.intent,
                    intent_reason=payload.intent_reason.strip() or "Classified from query goal.",
                    source="llm",
                )

        raw = invoke_chat_model(
            llm,
            [
                SystemMessage(content=_ANALYSIS_SYSTEM_PROMPT),
                HumanMessage(content=f"User message: {cleaned}"),
            ],
        )
        parsed = _validate_payload(raw)
        if parsed is not None:
            return parsed
    except Exception:
        # Sentiment/intent classification must never break the chatbot flow.
        pass

    return analyze_query_rule_based(cleaned)
