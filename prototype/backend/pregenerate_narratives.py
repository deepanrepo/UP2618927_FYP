"""Pre-generate cached LLM narratives for the demo CVEs, so the live demo
shows LLM narratives with no internet connection.

Run once, online, with ANTHROPIC_API_KEY set (in the repo's .env, or in the
container via --env-file):

    python prototype/backend/pregenerate_narratives.py

Writes prototype/backend/narrative_cache/<CVE>__<crit>__<exp>__<fw>__p<N>.json
for each scenario below: the six demo CVEs at their dataset-default context,
plus the Log4Shell what-if shown in demo screenshot 02. Existing cache
entries are kept; pass --refresh to regenerate them. Exits non-zero if any
scenario ends up on the template fallback, printing the reason (never the key).
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from prototype.backend.app.main import compute_score  # noqa: E402
from prototype.backend.app.narrative import generate_narrative  # noqa: E402

DEMO_CVES = [
    "CVE-2021-44228",  # Log4Shell
    "CVE-2021-34527",  # PrintNightmare
    "CVE-2017-0144",   # EternalBlue
    "CVE-2019-0708",   # BlueKeep
    "CVE-2020-1472",   # Zerologon
    "CVE-2024-4577",
]
NO_OVERRIDES = {"system_criticality": None, "internet_exposure": None, "firewall_depth": None}
# Same scenario as OVERRIDES in prototype/capture_screenshots.py (screenshot 02).
WHAT_IF = ("CVE-2021-44228", {**NO_OVERRIDES, "system_criticality": "Low", "internet_exposure": "Internal-only"})
SCENARIOS = [(cve_id, NO_OVERRIDES) for cve_id in DEMO_CVES] + [WHAT_IF]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="regenerate existing cache entries")
    args = parser.parse_args()

    failures = 0
    for cve_id, overrides in SCENARIOS:
        result = generate_narrative(compute_score(cve_id, overrides), use_cache=not args.refresh)
        status = "cached" if result["cached"] else result["source"]
        detail = result["model"] if result["source"] == "llm" else result["fallback_reason"]
        what_if = ",".join(f"{k}={v}" for k, v in result["context_overrides_applied"].items()) or "default"
        print(f"{cve_id:<16} {what_if:<55} {status:<8} {detail}")
        failures += result["source"] != "llm"

    if failures:
        print(f"\n{failures} scenario(s) not cached as LLM narratives; the demo will show the template for them.")
        sys.exit(1)


if __name__ == "__main__":
    main()
