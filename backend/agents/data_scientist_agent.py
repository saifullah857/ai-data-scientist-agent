"""
AI Data Scientist Agent (Agno + Groq).

The agent's job is strictly to REASON and EXPLAIN. All actual data
science work (profiling, EDA, preprocessing, training, evaluation) has
already happened deterministically via backend/tools/*.py before this
module is ever invoked. The agent is handed the *results* of that work
as structured facts and asked to explain them in plain language, or to
answer follow-up questions about them.

If Agno/Groq are unavailable, or the user's API key is invalid, we fall
back to a deterministic template-based explanation rather than pretending
the AI step succeeded (per the "explain the limitation" project rule).
"""

from __future__ import annotations

import json
import logging
from typing import Any

from backend.agents.prompts import EXPLAIN_RESULTS_PROMPT_TEMPLATE, SYSTEM_PROMPT

logger = logging.getLogger(__name__)


def _fallback_explanation(context: dict[str, Any]) -> str:
    """
    Deterministic, non-LLM explanation used when no Groq key is provided
    or the AI call fails. Ensures the user always gets *something*
    useful rather than a silent gap in the report.
    """
    profile = context.get("profile", {})
    quality = context.get("quality_issues", {})
    problem_type = context.get("problem_type", "unknown")
    reason = context.get("problem_type_reason", "")
    table = context.get("comparison_table", [])
    best_model = context.get("best_model", "N/A")

    lines = [
        f"This dataset has {profile.get('n_rows', '?')} rows and "
        f"{profile.get('n_columns', '?')} columns.",
        f"{quality.get('total_issues', 0)} data quality issue(s) were found "
        f"(missing values, duplicates, constant/high-cardinality columns, or outliers).",
        f"This was treated as a {problem_type} problem: {reason}",
    ]

    if table:
        top = table[0]
        metric_key = "f1" if problem_type == "classification" else "r2"
        lines.append(
            f"{len(table)} model(s) were trained and compared. The best "
            f"performing model was '{best_model}' with "
            f"{metric_key}={top.get(metric_key)}."
        )
    else:
        lines.append("No models were successfully trained.")

    lines.append(
        "(Note: this is a template-based summary. Provide a valid Groq API "
        "key to get a richer AI-generated explanation.)"
    )
    return "\n".join(lines)


def explain_results(groq_api_key: str | None, context: dict[str, Any], model_id: str = "llama-3.3-70b-versatile") -> dict[str, Any]:
    """
    Ask the Agno + Groq agent to explain the completed analysis.

    Returns a dict: {"explanation": str, "source": "ai" | "fallback", "error": str | None}
    """
    if not groq_api_key:
        return {
            "explanation": _fallback_explanation(context),
            "source": "fallback",
            "error": "No Groq API key was provided for this session.",
        }

    try:
        from agno.agent import Agent
        from agno.models.groq import Groq
    except ImportError as exc:
        logger.warning("Agno/Groq not installed: %s", exc)
        return {
            "explanation": _fallback_explanation(context),
            "source": "fallback",
            "error": "Agno/Groq packages are not installed on the server.",
        }

    try:
        agent = Agent(
            model=Groq(id=model_id, api_key=groq_api_key),
            instructions=SYSTEM_PROMPT,
            markdown=True,
        )

        prompt = EXPLAIN_RESULTS_PROMPT_TEMPLATE.format(
            profile=json.dumps(context.get("profile", {}), indent=2, default=str),
            quality_issues=json.dumps(context.get("quality_issues", {}), indent=2, default=str),
            problem_type=context.get("problem_type", "unknown"),
            problem_type_reason=context.get("problem_type_reason", ""),
            comparison_table=json.dumps(context.get("comparison_table", []), indent=2, default=str),
            best_model=context.get("best_model", "N/A"),
            feature_importance=json.dumps(context.get("feature_importance", []), indent=2, default=str),
        )

        response = agent.run(prompt)

        status = str(getattr(response, "status", "")).lower()
        if "error" in status:
            error_text = getattr(response, "content", None) or "Unknown Groq/Agno error."
            logger.error("Agno run finished with error status: %s", error_text)
            return {
                "explanation": _fallback_explanation(context),
                "source": "fallback",
                "error": f"AI explanation failed: {error_text}",
            }

        text = getattr(response, "content", None) or str(response)
        if not text or not text.strip():
            return {
                "explanation": _fallback_explanation(context),
                "source": "fallback",
                "error": "AI returned an empty response; showing a template-based summary instead.",
            }

        return {"explanation": text, "source": "ai", "error": None}

    except Exception as exc:  # noqa: BLE001 - never let AI explanation crash the pipeline
        logger.error("Groq/Agno explanation call failed: %s", type(exc).__name__)
        return {
            "explanation": _fallback_explanation(context),
            "source": "fallback",
            "error": f"AI explanation failed ({type(exc).__name__}); showing a template-based summary instead.",
        }
