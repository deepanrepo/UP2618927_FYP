"""Plain-English risk narratives for a scored CVE (project spec aim 4).

Two sources, same input:
    - "llm": a Claude-written narrative, grounded strictly in the score and
      SHAP values the backend already computed (see SYSTEM_PROMPT).
    - "template": a deterministic narrative built from the same values. Used
      whenever the LLM path is unavailable - no ANTHROPIC_API_KEY, an API
      error or refusal, a call slower than NARRATIVE_TIMEOUT_S, or LLM text
      that fails the grounding check - so the demo works with no internet.

Only LLM narratives that pass the grounding check are cached on disk, keyed
by CVE, context overrides and PROMPT_VERSION. The template is cheap and
deterministic, so it is regenerated on every request rather than cached.

Configuration is read from the environment at call time (main.py loads the
repo's .env): ANTHROPIC_API_KEY, NARRATIVE_MODEL, NARRATIVE_TIMEOUT_S,
NARRATIVE_CACHE_DIR. The API key is passed straight to the SDK client and is
never logged, returned or written to the cache.
"""

from __future__ import annotations

import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import anthropic

logger = logging.getLogger("prototype.narrative")

# Bump when SYSTEM_PROMPT or the payload shape changes, so cached narratives
# written under the old grounding rules are not served.
# v2: values rounded as the UI shows them; no raw field names in the text.
# v3: SHAP values quoted as "with a SHAP value of +0.72", never as a change.
PROMPT_VERSION = 3

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_TIMEOUT_S = 8.0
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "narrative_cache"

CONTEXT_FEATURES = ["system_criticality", "internet_exposure", "firewall_depth"]
EPSS_FEATURES = {"epss_score", "epss_percentile"}
TOP_N_DRIVERS = 3
# Raw field names: words joined by underscores (rule 8).
SNAKE_CASE = re.compile(r"\b[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+\b")
# A SHAP value phrased as an amount of change ("raises it by +0.72", rule 4).
SHAP_AS_CHANGE = re.compile(r"\bby\s*[+-]\s*\d")
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")

# Models that accept output_config.effort, and the subset that accepts the
# server-side refusal fallback (fallbacks="default"). Any other
# NARRATIVE_MODEL is called without either parameter.
EFFORT_MODELS = {
    "claude-opus-5-5", "claude-opus-5", "claude-fable-5-1", "claude-sonnet-5-5",
    "claude-haiku-5-5", "claude-opus-4-8", "claude-opus-4-7",
}
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-fable-5-1", "claude-sonnet-5-5"}

FEATURE_LABELS = {
    "cvss_base_score": "CVSS base score",
    "cvss_exploitability_score": "CVSS exploitability score",
    "cvss_impact_score": "CVSS impact score",
    "epss_score": "EPSS score",
    "epss_percentile": "EPSS percentile",
    "vulnerability_age_days": "vulnerability age (days)",
    "cvss_version": "CVSS version",
    "attack_vector": "attack vector",
    "attack_complexity": "attack complexity",
    "privileges_required": "privileges required",
    "user_interaction": "user interaction",
    "scope": "CVSS scope",
    "confidentiality_impact": "confidentiality impact",
    "integrity_impact": "integrity impact",
    "availability_impact": "availability impact",
    "cwe_id_grouped": "CWE category",
    "system_criticality": "system criticality",
    "internet_exposure": "internet exposure",
    "firewall_depth": "firewall depth",
}

SYSTEM_PROMPT = """You write short risk narratives for a security analyst. Each narrative explains one output of a research prototype: an XGBoost model's estimated probability that a vulnerability is listed in CISA's Known Exploited Vulnerabilities (KEV) catalogue, with its SHAP explanation.

The user message is a JSON object holding everything you may use. Its values are already rounded exactly as the analyst sees them on screen. Rules:
1. Use only the values in the JSON. Add no outside facts about the vulnerability (no product names, exploit history, CVSS vectors, news or dates), even if you recognise the CVE ID.
2. Write 3 to 5 plain-English sentences as a single paragraph. No headings, lists or markdown.
3. State the predicted probability and its percentage exactly as given, and say it is the model's estimate of KEV listing, not a certainty.
4. Name the three top drivers in the order given, using each one's label, and say whether it raises or lowers the estimate, as given by its direction. Quote any value or SHAP value exactly as given. Describe a SHAP value only as "with a SHAP value of +0.72" (using the given value); never write that a driver raises or lowers the estimate "by" an amount, or any wording that reads as a change in probability, because SHAP values are not in probability units.
5. Say that system criticality, internet exposure and firewall depth are simulated values, not real asset data. If any context factor is listed as overridden, say those factors were changed for this what-if scenario.
6. If CVSS version is a top driver, say that CVSS version reflects NVD re-scoring after publication rather than a property of the vulnerability itself.
7. Do not recommend specific patches or remediation steps.
8. Write in plain English only: never write a JSON key or raw field name (no words joined by underscores). Use no numbers other than those given in the JSON."""


class NarrativeUnavailable(Exception):
    """Raised inside the LLM path; the reason becomes fallback_reason."""


def _format_value(value: Any) -> str:
    """Same rule as the frontend: integers as-is, other numbers to 3 d.p.
    with trailing zeros dropped (unless rounding produced a whole number)."""
    if value is None:
        return "missing"
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        text = f"{value:.3f}"
        return text if text.endswith(".000") else text.rstrip("0")
    return str(value)


def display_value(feature: str, value: Any) -> str:
    """A feature value exactly as the UI shows it: EPSS score and percentile
    to 3 d.p. (trailing zeros kept), everything else via _format_value."""
    if feature in EPSS_FEATURES and isinstance(value, float):
        return f"{value:.3f}"
    return _format_value(value)


def display_shap(shap_value: float) -> str:
    """A SHAP value as the UI shows it: signed, 2 d.p."""
    return f"{shap_value:+.2f}"


def build_payload(score: dict[str, Any]) -> dict[str, Any]:
    """Reduce a /score response to the facts the narrative may use, rounded
    exactly as the UI displays them (P(KEV) to 3 d.p., percentage to 1 d.p.,
    feature values via display_value, SHAP to 2 d.p.). The model sees only
    these strings, so every number it can quote matches the screen. Context
    factors are keyed by their plain-English labels, not field names."""
    explanation = score["shap_explanation"]
    by_feature = {d["feature"]: d for d in explanation}
    top = explanation[:TOP_N_DRIVERS]
    p = score["predicted_probability"]
    return {
        "cve_id": score["cve_id"],
        "predicted_probability": f"{p:.3f}",
        "predicted_percentage": f"{p * 100:.1f}%",
        "top_drivers": [
            {
                "label": FEATURE_LABELS.get(d["feature"], d["feature"]),
                "value": display_value(d["feature"], d["feature_value"]),
                "shap_value": display_shap(d["shap_value"]),
                "direction": "raises" if d["shap_value"] >= 0 else "lowers",
            }
            for d in top
        ],
        "context": {FEATURE_LABELS[f]: display_value(f, by_feature[f]["feature_value"])
                    for f in CONTEXT_FEATURES},
        "context_overridden": sorted(FEATURE_LABELS[f] for f in score["context_overrides_applied"]),
        "cvss_version_is_top_driver": any(d["feature"] == "cvss_version" for d in top),
    }


def template_narrative(payload: dict[str, Any]) -> str:
    drivers = payload["top_drivers"]

    def describe(d: dict[str, Any]) -> str:
        return f"{d['label']} ({d['value']}), which {d['direction']} it, with a SHAP value of {d['shap_value']}"

    sentences = [
        f"The model estimates a probability of {payload['predicted_probability']} "
        f"({payload['predicted_percentage']}) that {payload['cve_id']} "
        f"is listed in CISA's Known Exploited Vulnerabilities catalogue; this is an estimate, not a certainty.",
        f"The largest driver is {describe(drivers[0])}.",
    ]
    if len(drivers) > 1:
        rest = [describe(d) for d in drivers[1:]]
        sentences.append(f"The next {'two are' if len(rest) == 2 else 'is'} {', and '.join(rest)}.")
    if payload["cvss_version_is_top_driver"]:
        sentences.append(
            "CVSS version reflects NVD re-scoring after publication rather than a property of the "
            "vulnerability itself."
        )
    ctx = payload["context"]
    # Kept in the same sentence so the narrative stays within 5 sentences.
    changed = payload["context_overridden"]
    overridden = ""
    if changed:
        names = changed[0] if len(changed) == 1 else ", ".join(changed[:-1]) + " and " + changed[-1]
        overridden = f"; {names} {'was' if len(changed) == 1 else 'were'} changed for this what-if scenario"
    sentences.append(
        f"System criticality ({ctx['system criticality']}), internet exposure "
        f"({ctx['internet exposure']}) and firewall depth "
        f"({ctx['firewall depth']}) are simulated values, not real asset data{overridden}."
    )
    return " ".join(sentences)


def _split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def allowed_numbers(payload: dict[str, Any]) -> set[str]:
    """Every number the narrative may quote: the rounded probability and
    percentage, and the drivers' rounded values and SHAP magnitudes."""
    allowed = {payload["predicted_probability"], payload["predicted_percentage"].rstrip("%")}
    for d in payload["top_drivers"]:
        allowed |= set(NUMBER.findall(d["value"]))
        allowed.add(d["shap_value"].lstrip("+-"))
    return allowed


def unsupported_numbers(text: str, payload: dict[str, Any]) -> list[str]:
    """Numbers in the text that are not in the payload as displayed. Codes that
    merely contain digits (the CVE ID, values such as CWE-22) are removed first."""
    stripped = text.replace(payload["cve_id"], " ")
    for value in [d["value"] for d in payload["top_drivers"]] + list(payload["context"].values()):
        if not NUMBER.fullmatch(value):
            stripped = stripped.replace(value, " ")
    allowed = allowed_numbers(payload)
    return sorted({n for n in NUMBER.findall(stripped) if n not in allowed})


def grounding_problems(text: str, payload: dict[str, Any]) -> list[str]:
    """Checks the LLM text against the rules a reader can verify mechanically,
    using the rounded values in the payload."""
    problems = []
    lower = text.lower()
    if payload["predicted_probability"] not in text and payload["predicted_percentage"] not in text:
        problems.append("probability_missing")
    for d in payload["top_drivers"]:
        if d["label"].lower() not in lower:
            problems.append(f"driver_missing:{d['label'].replace(' ', '-')}")
    if unsupported_numbers(text, payload):
        problems.append("unsupported_number")
    if SNAKE_CASE.search(text):
        problems.append("raw_field_name")
    if SHAP_AS_CHANGE.search(text):
        problems.append("shap_as_change")
    if "simulat" not in lower:
        problems.append("simulated_not_stated")
    if payload["cvss_version_is_top_driver"] and not re.search(r"re-?scor|re-?analy", lower):
        problems.append("cvss_version_caveat_missing")
    if not 3 <= len(_split_sentences(text)) <= 5:
        problems.append("sentence_count")
    return problems


def _call_llm(payload: dict[str, Any], api_key: str, model: str, timeout_s: float) -> tuple[str, str]:
    client = anthropic.Anthropic(api_key=api_key, timeout=timeout_s, max_retries=0)
    request: dict[str, Any] = {
        "model": model,
        "max_tokens": 2000,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": json.dumps(payload, indent=2)}],
    }
    if model in EFFORT_MODELS:
        request["output_config"] = {"effort": "low"}
    if model in FALLBACK_MODELS:
        response = client.beta.messages.create(
            betas=["server-side-fallback-2026-07-01"], fallbacks="default", **request
        )
    else:
        response = client.messages.create(**request)

    if response.stop_reason == "refusal":
        raise NarrativeUnavailable("refusal")
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    if not text:
        raise NarrativeUnavailable("empty_response")
    return text, response.model


_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="narrative")


def _cache_path(cache_dir: Path, cve_id: str, overrides: dict[str, str]) -> Path:
    parts = [cve_id] + [overrides.get(f, "default") for f in CONTEXT_FEATURES] + [f"p{PROMPT_VERSION}"]
    name = re.sub(r"[^A-Za-z0-9._-]", "-", "__".join(parts))
    return cache_dir / f"{name}.json"


def generate_narrative(score: dict[str, Any], use_cache: bool = True) -> dict[str, Any]:
    """Narrative for one /score result: cached LLM, fresh LLM, or template."""
    payload = build_payload(score)
    overrides = score["context_overrides_applied"]
    cache_dir = Path(os.environ.get("NARRATIVE_CACHE_DIR") or DEFAULT_CACHE_DIR)
    cache_file = _cache_path(cache_dir, score["cve_id"], overrides)
    base = {
        "cve_id": score["cve_id"],
        "predicted_probability": score["predicted_probability"],
        "context_overrides_applied": overrides,
        "prompt_version": PROMPT_VERSION,
    }

    if use_cache and cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        return {**base, "source": "llm", "model": cached["model"], "narrative": cached["narrative"],
                "cached": True, "fallback_reason": None}

    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    model = os.environ.get("NARRATIVE_MODEL", "").strip() or DEFAULT_MODEL
    timeout_s = float(os.environ.get("NARRATIVE_TIMEOUT_S") or DEFAULT_TIMEOUT_S)

    reason: Optional[str]
    if not api_key:
        reason = "no_api_key"
    else:
        future = _executor.submit(_call_llm, payload, api_key, model, timeout_s)
        try:
            text, served_by = future.result(timeout=timeout_s)
            problems = grounding_problems(text, payload)
            if problems:
                reason = "grounding_check_failed:" + ",".join(problems)
            else:
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps({
                    "cve_id": score["cve_id"], "context_overrides_applied": overrides,
                    "model": served_by, "prompt_version": PROMPT_VERSION, "narrative": text,
                    "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }, indent=2), encoding="utf-8")
                logger.info("narrative %s: llm (%s)", score["cve_id"], served_by)
                return {**base, "source": "llm", "model": served_by, "narrative": text,
                        "cached": False, "fallback_reason": None}
        except FutureTimeoutError:
            reason = "timeout"
        except NarrativeUnavailable as e:
            reason = str(e)
        except anthropic.APIStatusError as e:
            reason = f"api_error:{e.status_code}"
        except anthropic.APITimeoutError:
            reason = "timeout"
        except anthropic.APIConnectionError:
            reason = "connection_error"
        except Exception as e:  # never let the narrative break the demo
            reason = f"error:{type(e).__name__}"

    logger.info("narrative %s: template (%s)", score["cve_id"], reason)
    return {**base, "source": "template", "model": None, "narrative": template_narrative(payload),
            "cached": False, "fallback_reason": reason}
