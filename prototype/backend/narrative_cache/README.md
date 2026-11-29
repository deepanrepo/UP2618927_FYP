# Narrative cache

Grounded LLM narratives written by `POST /api/narrative/{cve_id}`, one JSON file per
CVE and context-override combination (`<CVE>__<criticality>__<exposure>__<firewall>__p<prompt version>.json`).
Only narratives that passed the grounding check are stored; the template fallback is never cached.

Pre-generate the demo CVEs (online, with `ANTHROPIC_API_KEY` in `.env`):

    python prototype/backend/pregenerate_narratives.py

Files here contain no API key. They are copied into the Docker image so the demo can serve them offline.
