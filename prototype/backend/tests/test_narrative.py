"""POST /api/narrative/{cve_id}: LLM path (Anthropic SDK mocked) and the
deterministic template fallback."""

import logging
import time
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from prototype.backend.app import narrative

FAKE_KEY = "sk-ant-test-SECRET-do-not-leak"
LOG4SHELL = "CVE-2021-44228"
ETERNALBLUE = "CVE-2017-0144"  # cvss_version is a top-3 driver


def _response(text, stop_reason="end_turn", model="claude-opus-5-5"):
    return SimpleNamespace(stop_reason=stop_reason, model=model,
                           content=[SimpleNamespace(type="text", text=text)])


class FakeAnthropic:
    """Stands in for anthropic.Anthropic; records calls and replays a behaviour."""

    calls = []
    behaviour = None

    def __init__(self, api_key=None, timeout=None, max_retries=None):
        FakeAnthropic.init_kwargs = {"api_key": api_key, "timeout": timeout, "max_retries": max_retries}
        create = self._create
        self.messages = SimpleNamespace(create=create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))

    def _create(self, **kwargs):
        FakeAnthropic.calls.append(kwargs)
        return FakeAnthropic.behaviour(kwargs)


@pytest.fixture
def fake_llm(monkeypatch):
    FakeAnthropic.calls = []
    monkeypatch.setattr(narrative.anthropic, "Anthropic", FakeAnthropic)
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    return FakeAnthropic


def grounded_text(score):
    """A narrative that satisfies every grounding rule for this score."""
    payload = narrative.build_payload(score)
    d = payload["top_drivers"]
    caveat = (" CVSS version reflects NVD re-scoring after publication, not the vulnerability itself."
              if payload["cvss_version_is_top_driver"] else "")
    return (f"The model estimates a {payload['predicted_probability']} probability that this CVE is in KEV."
            f" The top drivers are {d[0]['label']}, {d[1]['label']} and {d[2]['label']}."
            f" System criticality, internet exposure and firewall depth are simulated.{caveat}")


def score(client, cve_id, **params):
    return client.get(f"/api/cve/{cve_id}/score", params=params).json()


# --- LLM path -------------------------------------------------------------------

def test_llm_narrative_is_returned_and_grounded_in_the_score(client, fake_llm):
    s = score(client, LOG4SHELL)
    fake_llm.behaviour = lambda kw: _response(grounded_text(s))

    r = client.post(f"/api/narrative/{LOG4SHELL}")

    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "llm" and body["cached"] is False and body["fallback_reason"] is None
    assert body["narrative"] == grounded_text(s)
    assert body["predicted_probability"] == s["predicted_probability"]

    sent = fake_llm.calls[0]
    assert sent["model"] == narrative.DEFAULT_MODEL
    assert sent["fallbacks"] == "default" and sent["betas"] == ["server-side-fallback-2026-07-01"]
    assert sent["output_config"] == {"effort": "low"}
    user_json = sent["messages"][0]["content"]
    assert f'"{s["predicted_probability"]:.3f}"' in user_json
    assert all(d["label"] in user_json for d in s["shap_explanation"][:3])
    assert "simulated" in sent["system"] and "re-scoring" in sent["system"]
    assert FakeAnthropic.init_kwargs["timeout"] == narrative.DEFAULT_TIMEOUT_S


def test_narrative_model_comes_from_env(client, fake_llm, monkeypatch):
    monkeypatch.setenv("NARRATIVE_MODEL", "claude-haiku-4-5")
    s = score(client, LOG4SHELL)
    fake_llm.behaviour = lambda kw: _response(grounded_text(s), model="claude-haiku-4-5")

    body = client.post(f"/api/narrative/{LOG4SHELL}").json()

    assert body["source"] == "llm" and body["model"] == "claude-haiku-4-5"
    sent = fake_llm.calls[0]
    assert sent["model"] == "claude-haiku-4-5"
    assert "fallbacks" not in sent and "output_config" not in sent


def test_context_overrides_reach_the_prompt_and_the_cache_key(client, fake_llm, isolated_narrative_env):
    overrides = {"system_criticality": "High", "internet_exposure": "Internet-facing"}
    s = score(client, LOG4SHELL, **overrides)
    fake_llm.behaviour = lambda kw: _response(grounded_text(s))

    body = client.post(f"/api/narrative/{LOG4SHELL}", json=overrides).json()

    assert body["context_overrides_applied"] == overrides
    assert '"context_overridden": [\n    "internet exposure",\n    "system criticality"\n  ]' in fake_llm.calls[0]["messages"][0]["content"]
    names = [p.name for p in isolated_narrative_env.iterdir()]
    assert names == [f"{LOG4SHELL}__High__Internet-facing__default__p{narrative.PROMPT_VERSION}.json"]


def test_llm_narrative_is_cached_and_reused_without_a_second_call(client, fake_llm):
    s = score(client, LOG4SHELL)
    fake_llm.behaviour = lambda kw: _response(grounded_text(s))

    first = client.post(f"/api/narrative/{LOG4SHELL}").json()
    second = client.post(f"/api/narrative/{LOG4SHELL}").json()

    assert len(fake_llm.calls) == 1
    assert second["source"] == "llm" and second["cached"] is True
    assert second["narrative"] == first["narrative"]


def test_cached_narrative_is_served_without_a_key(client, fake_llm, monkeypatch):
    s = score(client, LOG4SHELL)
    fake_llm.behaviour = lambda kw: _response(grounded_text(s))
    client.post(f"/api/narrative/{LOG4SHELL}")
    monkeypatch.delenv("ANTHROPIC_API_KEY")

    body = client.post(f"/api/narrative/{LOG4SHELL}").json()

    assert body["source"] == "llm" and body["cached"] is True


def test_api_key_is_never_returned_logged_or_cached(client, fake_llm, caplog, isolated_narrative_env):
    s = score(client, LOG4SHELL)
    fake_llm.behaviour = lambda kw: _response(grounded_text(s))
    with caplog.at_level(logging.DEBUG):
        r = client.post(f"/api/narrative/{LOG4SHELL}")

    assert FAKE_KEY not in r.text
    assert FAKE_KEY not in caplog.text
    assert all(FAKE_KEY not in p.read_text() for p in isolated_narrative_env.iterdir())


# --- Fallback path ----------------------------------------------------------------

def assert_template(body, reason):
    assert body["source"] == "template"
    assert body["model"] is None and body["cached"] is False
    assert body["fallback_reason"] == reason
    assert 3 <= len(narrative._split_sentences(body["narrative"])) <= 5


def test_no_key_returns_template_without_calling_the_api(client, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("SDK client must not be created without a key")
    monkeypatch.setattr(narrative.anthropic, "Anthropic", boom)

    body = client.post(f"/api/narrative/{LOG4SHELL}").json()

    assert_template(body, "no_api_key")


def test_template_states_probability_top_three_drivers_and_simulated_context(client):
    s = score(client, LOG4SHELL)
    text = client.post(f"/api/narrative/{LOG4SHELL}").json()["narrative"]

    assert f"{s['predicted_probability']:.3f}" in text
    for d in s["shap_explanation"][:3]:
        assert narrative.FEATURE_LABELS[d["feature"]] in text
        assert ("raises" if d["shap_value"] >= 0 else "lowers") in text
    assert "simulated values, not real asset data" in text
    assert narrative.grounding_problems(text, narrative.build_payload(s)) == []


def test_template_adds_cvss_version_caveat_only_when_it_is_a_top_driver(client):
    eternalblue = client.post(f"/api/narrative/{ETERNALBLUE}").json()["narrative"]
    assert "NVD re-scoring after publication" in eternalblue

    s = score(client, LOG4SHELL)
    if all(d["feature"] != "cvss_version" for d in s["shap_explanation"][:3]):
        assert "re-scoring" not in client.post(f"/api/narrative/{LOG4SHELL}").json()["narrative"]


def test_template_mentions_what_if_overrides(client):
    body = client.post(f"/api/narrative/{LOG4SHELL}", json={"firewall_depth": "None"}).json()
    assert "changed for this what-if scenario" in body["narrative"]
    assert "firewall depth (None)" in body["narrative"]


def test_api_error_falls_back_to_template(client, fake_llm):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")

    def fail(kw):
        raise anthropic.InternalServerError("boom", response=httpx.Response(500, request=request), body=None)
    fake_llm.behaviour = fail

    assert_template(client.post(f"/api/narrative/{LOG4SHELL}").json(), "api_error:500")


def test_connection_error_falls_back_to_template(client, fake_llm):
    def offline(kw):
        raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com"))
    fake_llm.behaviour = offline

    assert_template(client.post(f"/api/narrative/{LOG4SHELL}").json(), "connection_error")


def test_slow_call_times_out_and_falls_back(client, fake_llm, monkeypatch):
    monkeypatch.setenv("NARRATIVE_TIMEOUT_S", "0.2")
    s = score(client, LOG4SHELL)

    def slow(kw):
        time.sleep(1.0)
        return _response(grounded_text(s))
    fake_llm.behaviour = slow

    started = time.monotonic()
    body = client.post(f"/api/narrative/{LOG4SHELL}").json()

    assert time.monotonic() - started < 0.9
    assert_template(body, "timeout")


def test_refusal_falls_back_to_template(client, fake_llm):
    fake_llm.behaviour = lambda kw: _response("", stop_reason="refusal")
    assert_template(client.post(f"/api/narrative/{LOG4SHELL}").json(), "refusal")


def test_ungrounded_llm_text_is_rejected_and_not_cached(client, fake_llm, isolated_narrative_env):
    fake_llm.behaviour = lambda kw: _response(
        "Log4Shell is a famous Apache flaw. Patch now. It is very dangerous.")

    body = client.post(f"/api/narrative/{LOG4SHELL}").json()

    assert body["source"] == "template"
    assert body["fallback_reason"].startswith("grounding_check_failed:")
    assert "probability_missing" in body["fallback_reason"]
    assert "simulated_not_stated" in body["fallback_reason"]
    assert not isolated_narrative_env.exists() or not any(isolated_narrative_env.iterdir())


def test_missing_cvss_version_caveat_is_rejected(client, fake_llm):
    s = score(client, ETERNALBLUE)
    text_without_caveat = grounded_text(s).replace(
        " CVSS version reflects NVD re-scoring after publication, not the vulnerability itself.", "")
    text_without_caveat += " This is a model estimate."
    fake_llm.behaviour = lambda kw: _response(text_without_caveat)

    body = client.post(f"/api/narrative/{ETERNALBLUE}").json()

    assert body["source"] == "template"
    assert "cvss_version_caveat_missing" in body["fallback_reason"]


def test_unknown_cve_and_invalid_override_are_rejected(client):
    assert client.post("/api/narrative/CVE-1999-0000").status_code == 404
    assert client.post(f"/api/narrative/{LOG4SHELL}", json={"firewall_depth": "Moat"}).status_code == 422


def test_score_returns_readable_labels_matching_the_narrative(client):
    s = score(client, LOG4SHELL)
    assert all(d["label"] == narrative.FEATURE_LABELS[d["feature"]] for d in s["shap_explanation"])
    assert s["shap_explanation"][0]["label"] == "EPSS score"


def test_template_rounds_values_so_nothing_is_cut_off():
    assert narrative._format_value(0.93275) == "0.933"
    assert narrative._format_value(0.9997862925529) == "1.000"
    assert narrative._format_value(3.9) == "3.9"
    assert narrative._format_value(10.0) == "10"


def test_health_reports_whether_the_llm_path_is_available_without_the_key(client, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert client.get("/api/health").json()["narrative_llm_available"] is False

    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    r = client.get("/api/health")
    assert r.json()["narrative_llm_available"] is True
    assert FAKE_KEY not in r.text


# --- Rounded payload and the v2 grounding checks ---------------------------------

def test_payload_is_rounded_exactly_as_the_ui_shows_it(client, fake_llm):
    s = score(client, LOG4SHELL)
    fake_llm.behaviour = lambda kw: _response(grounded_text(s))
    client.post(f"/api/narrative/{LOG4SHELL}")
    user_json = fake_llm.calls[0]["messages"][0]["content"]

    payload = narrative.build_payload(s)
    assert payload["predicted_probability"] == "0.354" and payload["predicted_percentage"] == "35.4%"
    assert [(d["label"], d["value"], d["shap_value"]) for d in payload["top_drivers"]] == [
        ("EPSS score", "0.933", "+1.81"), ("CVSS version", "3.1", "+0.72"), ("CVSS impact score", "6", "+0.55")]
    for raw in ("0.3539", "0.93275", "1.813"):
        assert raw not in user_json
    # Only the payload's own keys are snake_case; no feature field name is sent as a value.
    assert not any(f'"{d["feature"]}"' in user_json for d in s["shap_explanation"])


def test_epss_values_keep_three_decimal_places():
    assert narrative.display_value("epss_score", 0.25) == "0.250"
    assert narrative.display_value("epss_percentile", 0.9997862925529) == "1.000"
    assert narrative.display_value("cvss_base_score", 9.8) == "9.8"
    assert narrative.display_value("cvss_impact_score", 6.0) == "6"
    assert narrative.display_shap(-0.2911) == "-0.29"


def test_raw_field_name_in_llm_text_is_rejected(client, fake_llm):
    s = score(client, LOG4SHELL)
    text = grounded_text(s).replace("The model estimates", "The predicted_probability field estimates")
    fake_llm.behaviour = lambda kw: _response(text)

    body = client.post(f"/api/narrative/{LOG4SHELL}").json()

    assert body["source"] == "template"
    assert "raw_field_name" in body["fallback_reason"]


def test_unrounded_or_invented_numbers_are_rejected(client):
    s = score(client, LOG4SHELL)
    payload = narrative.build_payload(s)
    good = grounded_text(s)
    assert narrative.grounding_problems(good, payload) == []

    unrounded = good.replace("0.354", "0.3539")
    assert {"probability_missing", "unsupported_number"} <= set(narrative.grounding_problems(unrounded, payload))

    invented = good + " Roughly 1 in 3 such CVEs are exploited."
    assert narrative.unsupported_numbers(invented, payload) == ["1", "3"]


def test_values_with_digits_in_codes_are_not_mistaken_for_numbers(client):
    # CWE-22 is a top-3 driver here; its digits must not count as an invented number.
    payload = narrative.build_payload(score(client, "CVE-2025-1661", system_criticality="High",
                                            internet_exposure="Internal-only", firewall_depth="Hardened"))
    drivers = payload["top_drivers"]
    assert any(d["value"] == "CWE-22" for d in drivers)
    text = (f"For {payload['cve_id']} the model estimates {payload['predicted_probability']} "
            f"({payload['predicted_percentage']}), an estimate of KEV listing, not a certainty. "
            + " ".join(f"{d['label']} ({d['value']}, SHAP {d['shap_value']}) {d['direction']} it." for d in drivers)
            + " System criticality, internet exposure and firewall depth are simulated.")
    assert narrative.unsupported_numbers(text, payload) == []


def test_shap_value_phrased_as_a_change_is_rejected(client, fake_llm):
    s = score(client, LOG4SHELL)
    payload = narrative.build_payload(s)
    good = grounded_text(s) + " CVSS version has a SHAP value of +0.72."
    assert narrative.grounding_problems(good, payload) == []
    for bad in (" CVSS version raises it by +0.72.", " CVSS version raises it by + 0.72.",
                " A lower factor would reduce it by -0.55."):
        assert "shap_as_change" in narrative.grounding_problems(grounded_text(s) + bad, payload)

    fake_llm.behaviour = lambda kw: _response(grounded_text(s) + " CVSS version raises it by +0.72.")
    body = client.post(f"/api/narrative/{LOG4SHELL}").json()
    assert body["source"] == "template" and "shap_as_change" in body["fallback_reason"]


def test_template_uses_the_shap_value_wording():
    payload = {"cve_id": "CVE-X", "predicted_probability": "0.354", "predicted_percentage": "35.4%",
               "top_drivers": [{"label": "EPSS score", "value": "0.933", "shap_value": "+1.81", "direction": "raises"}],
               "context": {"system criticality": "High", "internet exposure": "Internet-facing", "firewall depth": "Standard"},
               "context_overridden": [], "cvss_version_is_top_driver": False}
    text = narrative.template_narrative(payload)
    assert "with a SHAP value of +1.81" in text
    assert not narrative.SHAP_AS_CHANGE.search(text)
