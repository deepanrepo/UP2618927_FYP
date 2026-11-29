import { useEffect, useRef, useState } from "react";

const EXAMPLE_CVES = ["CVE-2021-44228", "CVE-2017-0144", "CVE-2020-1472", "CVE-2024-4577"];
const SEVERITY_OPTIONS = ["Critical", "High", "Medium", "Low", "Unscored"];
const CONTEXT_FIELDS = ["system_criticality", "internet_exposure", "firewall_depth"];
const CONTEXT_LABELS = {
  system_criticality: "System criticality",
  internet_exposure: "Internet exposure",
  firewall_depth: "Firewall depth",
};
const SHAP_ROWS = 10;
const RANKED_COLUMNS = [
  { key: "rank", label: "Rank", title: "Position by P(KEV) within the current filter" },
  { key: "overall_rank", label: "Overall rank", title: "Position by P(KEV) across all test-split CVEs" },
  { key: "cve_id", label: "CVE" },
  { key: "published_year", label: "Published", title: "NVD publication year" },
  { key: "severity_band", label: "Severity", title: "CVSS base score band" },
  { key: "cvss_base_score", label: "CVSS" },
  { key: "epss_score", label: "EPSS" },
  { key: "predicted_probability", label: "P(KEV)", sortable: true, title: "XGBoost v3 estimate of KEV listing" },
  { key: "risk_score_v2", label: "Score v2", sortable: true, title: "Multi-factor scoring algorithm v2 (0 to 100)" },
  { key: "kev_label", label: "In KEV" },
];

// --- Formatting -------------------------------------------------------------------

// Integers as-is; other numbers to 3 d.p. with trailing zeros dropped, unless
// rounding produced a whole number (0.99979 -> "1.000"); EPSS score and
// percentile always to 3 d.p. Mirrors the backend narrative's display_value
// so the chart and the narrative agree.
const EPSS_FEATURES = new Set(["epss_score", "epss_percentile"]);

function formatValue(value, feature) {
  if (typeof value !== "number" || !Number.isFinite(value)) return value == null ? "missing" : String(value);
  if (EPSS_FEATURES.has(feature)) return value.toFixed(3);
  if (Number.isInteger(value)) return String(value);
  const text = value.toFixed(3);
  return text.endsWith(".000") ? text : text.replace(/0+$/, "");
}

function fixed(value, digits) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "n/a";
}

// Signed to `digits` d.p.; a value that rounds to zero is shown unsigned.
function signed(value, digits) {
  const text = Math.abs(value).toFixed(digits);
  if (Number(text) === 0) return text;
  return `${value > 0 ? "+" : "-"}${text}`;
}

// Difference of two values as displayed (each rounded first), so a change
// always matches the numbers shown next to it.
function displayedChange(before, after, digits) {
  return Number(after.toFixed(digits)) - Number(before.toFixed(digits));
}

function capitalise(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function formatDate(isoLike) {
  if (!isoLike) return "n/a";
  const d = new Date(isoLike.slice(0, 10) + "T00:00:00Z");
  return d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
}

// --- Routing (hash based, so every page has a shareable URL) ----------------------

function parseHash() {
  const parts = window.location.hash.replace(/^#\/?/, "").split("/");
  if (parts[0] === "cve") return { page: "cve", cveId: parts[1] ? decodeURIComponent(parts[1]) : null };
  if (["ranked", "evaluation", "explanations", "playground", "batch"].includes(parts[0])) return { page: parts[0] };
  return { page: "overview" };
}

function useRoute() {
  const [route, setRoute] = useState(parseHash);
  useEffect(() => {
    const onChange = () => setRoute(parseHash());
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  return route;
}

function go(path) {
  window.location.hash = path;
  window.scrollTo(0, 0);
}

// --- Shared pieces --------------------------------------------------------------

function SeverityChip({ band }) {
  return <span className={`chip-severity sev-${(band || "Unscored").toLowerCase()}`}>{band || "Unscored"}</span>;
}

function KevBadge({ inKev, long = false }) {
  const text = long ? (inKev ? "In CISA KEV" : "Not in KEV") : inKev ? "Yes" : "No";
  return <span className={`badge ${inKev ? "kev-yes" : "kev-no"}`}>{text}</span>;
}

function RiskBand({ probability, threshold }) {
  if (threshold == null) return null;
  const above = probability >= threshold;
  return (
    <span className={`risk-band ${above ? "above" : "below"}`}>
      {above ? "Above triage threshold" : "Below triage threshold"}
    </span>
  );
}

function Card({ title, subtitle, actions, children, className = "", id }) {
  return (
    <section className={`card ${className}`} id={id}>
      {(title || actions) && (
        <div className="card-head">
          <div>
            {title && <h2>{title}</h2>}
            {subtitle && <p className="card-subtitle">{subtitle}</p>}
          </div>
          {actions}
        </div>
      )}
      {children}
    </section>
  );
}

// --- Overview page --------------------------------------------------------------

function PrAucChart({ models }) {
  const sorted = [...models].sort((a, b) => b.pr_auc - a.pr_auc);
  const max = Math.max(...sorted.map((m) => m.pr_auc));
  const ours = new Set(["XGBoost v3", "Scoring algorithm v2"]);
  return (
    <div className="bar-chart" role="img" aria-label="Test PR-AUC by model">
      {sorted.map((m) => (
        <div className="bar-row" key={m.label}>
          <div className="bar-label">{m.label}</div>
          <div className="bar-track">
            <div className={`bar ${ours.has(m.label) ? "ours" : "baseline"}`} style={{ width: `${(m.pr_auc / max) * 88}%` }} />
            <span className="bar-value" style={{ left: `calc(${(m.pr_auc / max) * 88}% + 10px)` }}>
              {m.pr_auc.toFixed(3)}
            </span>
          </div>
        </div>
      ))}
      <div className="legend">
        <span><i className="swatch ours" /> Built in this project</span>
        <span><i className="swatch baseline" /> Comparison baselines</span>
      </div>
    </div>
  );
}

function OverviewPage({ overview, error }) {
  if (error) return <div className="error">Could not load the overview: {error}</div>;
  if (!overview) return <p className="muted">Loading…</p>;
  const { test_split: ts, test_pr_auc: pr } = overview;
  const byLabel = Object.fromEntries(pr.models.map((m) => [m.label, m]));
  const coverage = ["EPSS-only", "CVSS-only"].map((l) => `${l} ${byLabel[l].n_rows.toLocaleString("en-GB")}`).join(", ");
  return (
    <div className="overview">
      <Card className="intro">
        <h2 className="intro-title">Which vulnerabilities are most likely to be exploited, and why?</h2>
        <p className="lead">
          This tool estimates, for each published vulnerability (CVE), the probability that it will be listed in
          CISA&apos;s Known Exploited Vulnerabilities (KEV) catalogue. An XGBoost model trained on public NVD, EPSS
          and CVSS data produces the estimate; SHAP values show which features raised or lowered it; and a short
          plain-English narrative summarises each explanation.
        </p>
        <div className="button-row">
          <button className="primary" onClick={() => go("/cve/CVE-2021-44228")}>Explore a CVE (Log4Shell)</button>
          <button className="ghost" onClick={() => go("/ranked")}>Browse the ranked list</button>
        </div>
      </Card>

      <div className="facts">
        <div className="fact">
          <div className="fact-value">{ts.n_cves.toLocaleString("en-GB")}</div>
          <div className="fact-label">Test-split CVEs</div>
          <div className="fact-note">Published {ts.years.replace("-", " to ")}</div>
        </div>
        <div className="fact">
          <div className="fact-value">{ts.kev_positive.toLocaleString("en-GB")}</div>
          <div className="fact-label">KEV-positive in test</div>
          <div className="fact-note">{ts.kev_rate_pct.toFixed(2)}% of test CVEs</div>
        </div>
        {pr.models.map((m) => (
          <div className="fact pr" key={m.label}>
            <div className="fact-value">{m.pr_auc.toFixed(3)}</div>
            <div className="fact-label">{m.label}</div>
            <div className="fact-note">Test PR-AUC</div>
          </div>
        ))}
      </div>
      <p className="source">Sources: {ts.source} (counts), {pr.source} (PR-AUC).</p>

      <div className="overview-grid">
        <Card title="Test PR-AUC by model" subtitle="Area under the precision-recall curve, 2024 to 2025 test split. Higher is better.">
          <PrAucChart models={pr.models} />
          <p className="source">
            Source: {pr.source}. A random ranking would score about {(ts.kev_rate_pct / 100).toFixed(3)} (the test
            KEV rate). EPSS-only and CVSS-only are evaluated on the CVEs that have a score ({coverage}).
          </p>
        </Card>
        <Card title="About this prototype" className="notice">
          <ul className="notice-list">
            <li>
              <strong>Simulated context.</strong> System criticality, internet exposure and firewall depth are
              simulated values, not real asset data. No organisational data is used anywhere.
            </li>
            <li>
              <strong>A demonstration, not the research result.</strong> The prototype shows the trained model and
              its explanations in use. The evaluation, comparisons and conclusions are in the dissertation.
            </li>
            <li>
              <strong>Narratives are generated from the numbers on screen.</strong> They are written by a large language model from
              the score and SHAP values only, checked in code, and fall back to a template when offline.
            </li>
          </ul>
        </Card>
      </div>
    </div>
  );
}

// --- CVE detail page ------------------------------------------------------------

// Diverging bar chart: bars that raise the estimate extend right of the zero
// line, bars that lower it extend left. The zero line sits where the data's
// negative and positive ranges meet, leaving room for the value labels.
const PLOT_PAD = 12;  // % of the plot kept free at each end for labels

function ShapChart({ drivers }) {
  const rows = drivers.slice(0, SHAP_ROWS);
  const maxPos = Math.max(0, ...rows.map((d) => d.shap_value));
  const maxNeg = Math.max(0, ...rows.map((d) => -d.shap_value));
  const span = Math.max(maxPos + maxNeg, 1e-9);
  const usable = 100 - 2 * PLOT_PAD;
  const zero = PLOT_PAD + (maxNeg / span) * usable;
  return (
    <div className="shap-chart">
      {rows.map((d) => {
        const width = (Math.abs(d.shap_value) / span) * usable;
        const positive = d.shap_value >= 0;
        return (
          <div className="shap-row" key={d.feature}>
            <div className="shap-label" title={d.feature}>
              <span className="shap-name">{capitalise(d.label)}</span>
              <span className="shap-feature-value">{formatValue(d.feature_value, d.feature)}</span>
            </div>
            <div className="shap-plot">
              <div className="zero-line" style={{ left: `${zero}%` }} />
              <div
                className={`shap-bar ${positive ? "raises" : "lowers"}`}
                style={positive ? { left: `${zero}%`, width: `${width}%` } : { right: `${100 - zero}%`, width: `${width}%` }}
              />
              <span
                className="shap-number"
                style={positive
                  ? { left: `calc(${zero + width}% + 8px)` }
                  : { right: `calc(${100 - zero + width}% + 8px)` }}
              >
                {signed(d.shap_value, 2)}
              </span>
            </div>
          </div>
        );
      })}
    </div>
  );
}

function NarrativePanel({ narrative, loading, title = "Risk narrative" }) {
  const badge = narrative
    ? narrative.source === "llm" ? `LLM${narrative.cached ? " (cached)" : ""}` : "Template"
    : null;
  return (
    <div className="narrative">
      <div className="narrative-header">
        <h3>{title}</h3>
        {badge && <span className={`badge ${narrative.source === "llm" ? "llm" : "template"}`}>{badge}</span>}
      </div>
      {loading && <p className="muted">Generating narrative…</p>}
      {!loading && narrative && (
        <>
          <p className="narrative-text">{narrative.narrative}</p>
          <p className="narrative-footer">
            {narrative.source === "llm"
              ? "Written by a large language model from the score and SHAP values above only."
              : "Template narrative (offline)"}
          </p>
        </>
      )}
      {!loading && !narrative && <p className="muted">Narrative unavailable.</p>}
    </div>
  );
}

async function fetchJson(url, options) {
  const res = await fetch(url, options);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${res.status})`);
  }
  return res.json();
}

function fetchScore(cveId, overrides = {}) {
  const params = new URLSearchParams(Object.entries(overrides).filter(([, v]) => v));
  return fetchJson(`/api/cve/${encodeURIComponent(cveId)}/score?${params}`);
}

function fetchNarrative(score) {
  return fetchJson(`/api/narrative/${encodeURIComponent(score.cve_id)}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(score.context_overrides_applied),
  });
}

function contextValues(score) {
  const byFeature = Object.fromEntries(score.shap_explanation.map((d) => [d.feature, d.feature_value]));
  return Object.fromEntries(CONTEXT_FIELDS.map((f) => [f, byFeature[f]]));
}

function SummaryCard({ score, threshold }) {
  return (
    <Card className="summary">
      <div className="summary-id">{score.cve_id}</div>
      <div className="badge-row">
        <KevBadge inKev={score.kev_label} long />
        <span className="badge split">{capitalise(score.split)} split</span>
        <SeverityChip band={score.severity_band} />
      </div>
      <div className="pkev">
        <div className="pkev-label">Predicted P(KEV)</div>
        <div className="pkev-value" data-testid="pkev">{score.predicted_probability.toFixed(3)}</div>
        <RiskBand probability={score.predicted_probability} threshold={threshold} />
        {threshold != null && (
          <div className="pkev-note">
            Triage threshold {threshold.toFixed(3)} (F2-optimal, results/threshold_analysis.csv). The model&apos;s
            estimate of KEV listing, not a certainty.
          </div>
        )}
      </div>
      <dl className="metrics">
        <div><dt>CVSS base score</dt><dd>{fixed(score.cvss_base_score, 1)}</dd></div>
        <div><dt>EPSS score</dt><dd>{fixed(score.epss_score, 3)}</dd></div>
        <div><dt>Published</dt><dd>{formatDate(score.published_date)}</dd></div>
      </dl>
    </Card>
  );
}

function WhatIfPanel({ base, contextOptions, threshold }) {
  const original = contextValues(base);
  const [choice, setChoice] = useState({ system_criticality: "", internet_exposure: "", firewall_depth: "" });
  const [whatIf, setWhatIf] = useState(null);
  const [narrative, setNarrative] = useState(null);
  const [narrativeLoading, setNarrativeLoading] = useState(false);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState(null);
  const latest = useRef(0);

  const chosen = Object.fromEntries(Object.entries(choice).filter(([f, v]) => v && v !== original[f]));
  const canRun = Object.keys(chosen).length > 0 && !running;

  async function run() {
    const request = ++latest.current;
    setRunning(true);
    setError(null);
    setNarrative(null);
    try {
      const scored = await fetchScore(base.cve_id, chosen);
      if (request !== latest.current) return;
      setWhatIf(scored);
      setNarrativeLoading(true);
      const n = await fetchNarrative(scored).catch(() => null);
      if (request === latest.current) setNarrative(n);
    } catch (e) {
      if (request === latest.current) { setError(e.message); setWhatIf(null); }
    } finally {
      if (request === latest.current) { setRunning(false); setNarrativeLoading(false); }
    }
  }

  const before = base.predicted_probability;
  const after = whatIf ? whatIf.predicted_probability : null;
  const change = whatIf ? displayedChange(before, after, 3) : 0;
  const shapChanges = whatIf
    ? (() => {
        const old = Object.fromEntries(base.shap_explanation.map((d) => [d.feature, d]));
        return whatIf.shap_explanation
          .map((d) => {
            const before = old[d.feature].shap_value;
            return { ...d, before, after: d.shap_value, change: displayedChange(before, d.shap_value, 2) };
          })
          .filter((d) => Math.abs(d.change) >= 0.005)
          .sort((a, b) => Math.abs(b.change) - Math.abs(a.change))
          .slice(0, 6);
      })()
    : [];
  const whatIfContext = whatIf ? contextValues(whatIf) : null;

  return (
    <Card
      id="what-if"
      className="what-if"
      title="What-if: simulated context"
      subtitle="Re-score the same CVE under a different hypothetical asset context. These three factors are simulated values, not real asset data."
      actions={<span className="badge simulated">Simulated context</span>}
    >
      <div className="what-if-controls">
        {CONTEXT_FIELDS.map((field) => (
          <div key={field} className="field">
            <label htmlFor={field}>{CONTEXT_LABELS[field]}</label>
            <select id={field} value={choice[field]} onChange={(e) => setChoice({ ...choice, [field]: e.target.value })}>
              <option value="">Dataset value ({original[field]})</option>
              {(contextOptions?.[field] || []).map((opt) => <option key={opt} value={opt}>{opt}</option>)}
            </select>
          </div>
        ))}
        <button className="primary" onClick={run} disabled={!canRun}>{running ? "Scoring…" : "Run what-if"}</button>
      </div>
      {error && <div className="error">{error}</div>}

      {whatIf && (
        <>
          <div className="what-if-grid">
            <div className="compare-pkev">
              <div className="compare-col">
                <div className="compare-head">Original P(KEV)</div>
                <div className="compare-value" data-testid="pkev-original">{before.toFixed(3)}</div>
                <RiskBand probability={before} threshold={threshold} />
              </div>
              <div className="compare-arrow" aria-hidden="true">→</div>
              <div className="compare-col">
                <div className="compare-head">What-if P(KEV)</div>
                <div className="compare-value what-if-value" data-testid="pkev-whatif">{after.toFixed(3)}</div>
                <RiskBand probability={after} threshold={threshold} />
              </div>
              <div className={`compare-delta ${change > 0 ? "up" : change < 0 ? "down" : ""}`}>
                Change {signed(change, 3)}
              </div>
            </div>

            <table className="compare-table">
              <thead><tr><th>Simulated factor</th><th>Original</th><th>What-if</th></tr></thead>
              <tbody>
                {CONTEXT_FIELDS.map((f) => {
                  const changed = f in whatIf.context_overrides_applied;
                  return (
                    <tr key={f} className={changed ? "changed" : undefined}>
                      <td>{CONTEXT_LABELS[f]}</td>
                      <td>{original[f]}</td>
                      <td>{whatIfContext[f]}{changed && <span className="changed-tag">changed</span>}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>

            <table className="compare-table">
              <thead><tr><th>SHAP change</th><th>Original</th><th>What-if</th><th>Change</th></tr></thead>
              <tbody>
                {shapChanges.length === 0 && (
                  <tr><td colSpan={4} className="muted">No SHAP value changed at 2 d.p.</td></tr>
                )}
                {shapChanges.map((d) => (
                  <tr key={d.feature}>
                    <td>{capitalise(d.label)}</td>
                    <td>{signed(d.before, 2)}</td>
                    <td>{signed(d.after, 2)}</td>
                    <td className={d.change >= 0 ? "delta-up" : "delta-down"}>{signed(d.change, 2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <NarrativePanel narrative={narrative} loading={narrativeLoading} title="What-if narrative" />
        </>
      )}
    </Card>
  );
}

function CvePage({ cveId, threshold, contextOptions }) {
  const [input, setInput] = useState(cveId || "");
  const [score, setScore] = useState(null);
  const [narrative, setNarrative] = useState(null);
  const [narrativeLoading, setNarrativeLoading] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    setInput(cveId || "");
    if (!cveId) { setScore(null); return undefined; }
    let current = true;  // ignore responses for a CVE the user has already left
    setLoading(true);
    setError(null);
    setNarrative(null);
    fetchScore(cveId)
      .then((s) => {
        if (!current) return;
        setScore(s);
        setNarrativeLoading(true);
        fetchNarrative(s)
          .then((n) => current && setNarrative(n))
          .catch(() => current && setNarrative(null))
          .finally(() => current && setNarrativeLoading(false));
      })
      .catch((e) => { if (current) { setError(e.message); setScore(null); } })
      .finally(() => current && setLoading(false));
    return () => { current = false; };
  }, [cveId]);

  function submit(e) {
    e.preventDefault();
    const id = input.trim().toUpperCase();
    if (id) go(`/cve/${encodeURIComponent(id)}`);
  }

  return (
    <div className="cve-page">
      <form className="search card" onSubmit={submit}>
        <label htmlFor="cve-input">CVE ID</label>
        <input id="cve-input" value={input} onChange={(e) => setInput(e.target.value)} placeholder="e.g. CVE-2021-44228" />
        <button className="primary" type="submit" disabled={loading || !input.trim()}>{loading ? "Scoring…" : "Score"}</button>
        <div className="examples">
          <span className="muted">Examples:</span>
          {EXAMPLE_CVES.map((id) => (
            <button type="button" key={id} className="chip" onClick={() => go(`/cve/${id}`)}>{id}</button>
          ))}
        </div>
      </form>

      {error && <div className="error">{error}</div>}
      {!cveId && !error && <p className="muted empty">Enter a CVE ID above, or open one from the ranked list.</p>}

      {score && score.cve_id === cveId && (
        <>
          <div className="detail-grid">
            <SummaryCard score={score} threshold={threshold} />
            <Card
              className="shap-card"
              title="SHAP explanation"
              subtitle={`Top ${SHAP_ROWS} features by impact on this estimate, with each feature's value.`}
              actions={
                <div className="legend">
                  <span><i className="swatch raises" /> Raises</span>
                  <span><i className="swatch lowers" /> Lowers</span>
                </div>
              }
            >
              <ShapChart drivers={score.shap_explanation} />
            </Card>
          </div>
          <Card className="narrative-card">
            <NarrativePanel narrative={narrative} loading={narrativeLoading} />
          </Card>
          <WhatIfPanel key={score.cve_id} base={score} contextOptions={contextOptions} threshold={threshold} />
        </>
      )}
    </div>
  );
}

// --- Ranked list page ------------------------------------------------------------

function RankedPage() {
  const [filters, setFilters] = useState({ severity: "", year: "", limit: 15 });
  const [sort, setSort] = useState({ by: "predicted_probability", order: "desc" });
  const [offset, setOffset] = useState(0);
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    const params = new URLSearchParams({ limit: filters.limit, offset, sort_by: sort.by, order: sort.order });
    if (filters.severity) params.set("severity", filters.severity);
    if (filters.year) params.set("year", filters.year);
    // Only the latest filter/sort/page may update the table: a newer change
    // aborts the request in flight, so a slow earlier response can't overwrite it.
    const controller = new AbortController();
    setLoading(true);
    fetch(`/api/ranked?${params}`, { signal: controller.signal })
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`Request failed (${r.status})`))))
      .then((d) => { setData(d); setError(null); })
      .catch((e) => { if (e.name !== "AbortError") setError(e.message); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [filters, sort, offset]);

  function update(change) {
    setFilters({ ...filters, ...change });
    setOffset(0);
  }

  function toggleSort(key) {
    setSort((s) => (s.by === key ? { by: key, order: s.order === "desc" ? "asc" : "desc" } : { by: key, order: "desc" }));
    setOffset(0);
  }

  const total = data?.total_matching ?? 0;
  const pages = Math.max(1, Math.ceil(total / filters.limit));
  const page = Math.floor(offset / filters.limit) + 1;

  return (
    <Card
      className="ranked-card"
      title="Ranked test-split CVEs"
      subtitle="CVEs published 2024 to 2025, scored by XGBoost v3 (P(KEV)) and scoring algorithm v2 (0 to 100) under simulated context. Click a row to open it."
      actions={data && <div className="match-count">{total.toLocaleString("en-GB")} matching</div>}
    >
      <div className="filters">
        <div className="field">
          <label htmlFor="severity">Severity</label>
          <select id="severity" value={filters.severity} onChange={(e) => update({ severity: e.target.value })}>
            <option value="">All</option>
            {SEVERITY_OPTIONS.map((s) => <option key={s} value={s}>{s}</option>)}
          </select>
        </div>
        <div className="field">
          <label htmlFor="year">Published</label>
          <select id="year" value={filters.year} onChange={(e) => update({ year: e.target.value })}>
            <option value="">All</option>
            {(data?.available_years || []).map((y) => <option key={y} value={y}>{y}</option>)}
          </select>
        </div>
        <div className="field">
          <label htmlFor="sort">Sort by</label>
          <select id="sort" value={`${sort.by}:${sort.order}`} onChange={(e) => {
            const [by, order] = e.target.value.split(":");
            setSort({ by, order });
            setOffset(0);
          }}>
            <option value="predicted_probability:desc">P(KEV), highest first</option>
            <option value="predicted_probability:asc">P(KEV), lowest first</option>
            <option value="risk_score_v2:desc">Score v2, highest first</option>
            <option value="risk_score_v2:asc">Score v2, lowest first</option>
          </select>
        </div>
        <div className="field">
          <label htmlFor="limit">Rows per page</label>
          <select id="limit" value={filters.limit} onChange={(e) => update({ limit: Number(e.target.value) })}>
            {[10, 15, 25, 50, 100].map((n) => <option key={n} value={n}>{n}</option>)}
          </select>
        </div>
      </div>
      {error && <div className="error">{error}</div>}
      <div className="table-wrap">
        <table className="ranked">
          <thead>
            <tr>
              {RANKED_COLUMNS.map((c) => (
                <th
                  key={c.key}
                  className={c.sortable ? "sortable" : undefined}
                  title={c.title}
                  onClick={c.sortable ? () => toggleSort(c.key) : undefined}
                >
                  {c.label}
                  {c.sortable && <span className="sort-mark">{sort.by === c.key ? (sort.order === "desc" ? " ▼" : " ▲") : " ↕"}</span>}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className={loading ? "loading" : undefined}>
            {(data?.items || []).map((row) => (
              <tr key={row.cve_id} onClick={() => go(`/cve/${row.cve_id}`)} title={`Open ${row.cve_id}`}>
                <td>{row.rank}</td>
                <td className="muted">{row.overall_rank}</td>
                <td className="mono">{row.cve_id}</td>
                <td>{row.published_year}</td>
                <td><SeverityChip band={row.severity_band} /></td>
                <td>{fixed(row.cvss_base_score, 1)}</td>
                <td>{fixed(row.epss_score, 3)}</td>
                <td className="strong">{fixed(row.predicted_probability, 3)}</td>
                <td>{fixed(row.risk_score_v2, 1)}</td>
                <td><KevBadge inKev={row.kev_label} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="pager">
        <span className="muted">
          {total === 0 ? "No CVEs match." : `Showing ${(offset + 1).toLocaleString("en-GB")} to ${Math.min(offset + filters.limit, total).toLocaleString("en-GB")} of ${total.toLocaleString("en-GB")}`}
        </span>
        <div className="pager-buttons">
          <button className="ghost" onClick={() => setOffset(Math.max(0, offset - filters.limit))} disabled={offset === 0 || loading}>Previous</button>
          <span>Page {page.toLocaleString("en-GB")} of {pages.toLocaleString("en-GB")}</span>
          <button className="ghost" onClick={() => setOffset(offset + filters.limit)} disabled={offset + filters.limit >= total || loading}>Next</button>
        </div>
      </div>
    </Card>
  );
}

// --- Shared loading for the analysis pages ------------------------------------------

function useJson(url) {
  const [state, setState] = useState({ data: null, error: null });
  useEffect(() => {
    fetchJson(url).then((data) => setState({ data, error: null })).catch((e) => setState({ data: null, error: e.message }));
  }, [url]);
  return state;
}

function pct(value, digits = 1) {
  return `${(value * 100).toFixed(digits)}%`;
}

// --- Evaluation page ---------------------------------------------------------------

// Built in this project: purple shades; comparison baselines: blue shades and grey.
const CURVE_COLOURS = {
  "XGBoost v3": "#621360",
  "Scoring algorithm v2": "#b2589f",
  "EPSS-only": "#0078b4",
  "Logistic Regression": "#5fb0d9",
  "CVSS-only": "#8a8494",
};

// At most `max` points for drawing (the first and last are always kept). The
// areas shown come from the full curves in the results file, not from these.
function thin(xs, ys, max = 900) {
  if (xs.length <= max) return xs.map((x, i) => [x, ys[i]]);
  const step = (xs.length - 1) / (max - 1);
  const out = [];
  for (let k = 0; k < max; k++) {
    const i = Math.round(k * step);
    out.push([xs[i], ys[i]]);
  }
  return out;
}

function CurveChart({ kind, models, operatingPoint }) {
  const W = 520, H = 400, L = 56, R = 16, T = 14, B = 46;
  const px = (x) => L + x * (W - L - R);
  const py = (y) => T + (1 - y) * (H - T - B);
  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1];
  const xLabel = kind === "pr" ? "Recall" : "False positive rate";
  const yLabel = kind === "pr" ? "Precision" : "True positive rate";
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="curve-chart" role="img" aria-label={`${yLabel} against ${xLabel}`}>
      {ticks.map((t) => (
        <g key={t}>
          <line x1={px(t)} x2={px(t)} y1={py(0)} y2={py(1)} className="grid" />
          <line x1={px(0)} x2={px(1)} y1={py(t)} y2={py(t)} className="grid" />
          <text x={px(t)} y={py(0) + 18} className="tick" textAnchor="middle">{t.toFixed(1)}</text>
          <text x={px(0) - 8} y={py(t) + 4} className="tick" textAnchor="end">{t.toFixed(1)}</text>
        </g>
      ))}
      {kind === "roc" && <line x1={px(0)} y1={py(0)} x2={px(1)} y2={py(1)} className="chance" />}
      {models.map((m) => {
        const pts = kind === "pr" ? thin(m.pr.recall, m.pr.precision) : thin(m.roc.fpr, m.roc.tpr);
        const d = pts.map(([x, y], i) => `${i ? "L" : "M"}${px(x).toFixed(1)},${py(y).toFixed(1)}`).join("");
        return <path key={m.label} d={d} fill="none" stroke={CURVE_COLOURS[m.label]} strokeWidth={m.label === "XGBoost v3" ? 2.6 : 1.8} />;
      })}
      {operatingPoint && (
        <g className="op-point" data-testid="operating-point">
          <circle cx={px(operatingPoint.recall)} cy={py(operatingPoint.precision)} r="6" />
          <text x={px(operatingPoint.recall) + 10} y={py(operatingPoint.precision) - 10} className="op-label">
            F2 threshold {operatingPoint.threshold.toFixed(4)}
          </text>
        </g>
      )}
      <text x={(px(0) + px(1)) / 2} y={H - 6} className="axis-label" textAnchor="middle">{xLabel}</text>
      <text x={14} y={(py(0) + py(1)) / 2} className="axis-label" textAnchor="middle" transform={`rotate(-90 14 ${(py(0) + py(1)) / 2})`}>{yLabel}</text>
    </svg>
  );
}

function CurveLegend({ models, kind }) {
  return (
    <ul className="curve-legend">
      {models.map((m) => (
        <li key={m.label}>
          <i style={{ background: CURVE_COLOURS[m.label] }} />
          {m.label}
          <span className="muted"> {kind === "pr" ? "PR-AUC" : "ROC-AUC"} {(kind === "pr" ? m.pr_auc_from_curve : m.roc_auc_from_curve).toFixed(4)}</span>
        </li>
      ))}
    </ul>
  );
}

// Horizontal bars for a signed change: positive (the factor helped, removing it
// lowered PR-AUC) extends right in purple, negative extends left in blue.
function DropBars({ rows, testId }) {
  const max = Math.max(...rows.map((r) => Math.abs(r.value)));
  return (
    <div className="drop-bars" data-testid={testId}>
      {rows.map((r) => {
        const w = (Math.abs(r.value) / max) * 46;
        return (
          <div className="drop-row" key={r.label}>
            <div className="drop-label" title={r.note}>{r.label}</div>
            <div className="drop-track">
              <div className="drop-zero" />
              <div className={`drop-bar ${r.value >= 0 ? "pos" : "neg"}`}
                   style={r.value >= 0 ? { left: "50%", width: `${w}%` } : { right: "50%", width: `${w}%` }} />
              <span className="drop-value" style={r.value >= 0 ? { left: `calc(50% + ${w}% + 6px)` } : { right: `calc(50% + ${w}% + 6px)` }}>
                {signed(r.value, 4)}
              </span>
            </div>
          </div>
        );
      })}
      <div className="drop-axis"><span>Removing it raised PR-AUC</span><span>Removing it lowered PR-AUC</span></div>
    </div>
  );
}

function EvaluationPage() {
  const { data, error } = useJson("/api/evaluation");
  if (error) return <div className="error">Could not load the evaluation: {error}</div>;
  if (!data) return <p className="muted">Loading…</p>;
  const { curves, operating_point: op, matched_recall: mr, feature_group_ablation: fg, weight_ablation: wa, models } = data;
  const [v3row, epssRow] = [mr.rows.find((r) => r.model.startsWith("XGBoost")), mr.rows.find((r) => r.model.startsWith("EPSS"))];
  const sortedModels = [...models.rows].sort((a, b) => b.test_pr_auc - a.test_pr_auc);
  return (
    <div className="analysis">
      <div className="two-col">
        <Card title="Precision-recall curves" subtitle="Test split (2024 to 2025). The marker is XGBoost v3 at its F2 operating point.">
          <CurveChart kind="pr" models={curves.models} operatingPoint={op} />
          <CurveLegend models={curves.models} kind="pr" />
        </Card>
        <Card title="ROC curves" subtitle="Test split (2024 to 2025). The diagonal is a random ranking.">
          <CurveChart kind="roc" models={curves.models} />
          <CurveLegend models={curves.models} kind="roc" />
        </Card>
      </div>
      <p className="source">
        Curve points: {curves.source}; each area is computed from the stored points and equals {curves.auc_source} to 4
        decimal places. EPSS-only and CVSS-only cover the CVEs that have a score
        ({curves.models.filter((m) => m.label.endsWith("-only")).map((m) => `${m.label} ${m.n_rows.toLocaleString("en-GB")}`).join(", ")}).
      </p>

      <div className="two-col">
        <Card title="Operating point: XGBoost v3" subtitle={capitalise(op.basis) + "."} className="op-card">
          <div className="facts compact" data-testid="op-facts">
            <div className="fact"><div className="fact-value">{op.threshold.toFixed(4)}</div><div className="fact-label">Threshold</div></div>
            <div className="fact"><div className="fact-value">{pct(op.precision)}</div><div className="fact-label">Precision (test)</div></div>
            <div className="fact"><div className="fact-value">{pct(op.recall)}</div><div className="fact-label">Recall (test)</div></div>
            <div className="fact"><div className="fact-value">{op.f2.toFixed(3)}</div><div className="fact-label">F2 (test)</div></div>
          </div>
          <p className="source">Source: {op.source}.</p>
        </Card>
        <Card title="Matched-recall comparison" subtitle={`Both flag enough CVEs to catch ${pct(v3row.recall)} of the test KEV-positives. How many of the flagged CVEs are in KEV?`}>
          <div className="matched" data-testid="matched-recall">
            <div className="matched-item epss">
              <div className="fact-value">{pct(epssRow.precision)}</div>
              <div className="fact-label">EPSS-only precision</div>
              <div className="fact-note">threshold {epssRow.threshold.toFixed(4)}, recall {pct(epssRow.recall)}</div>
            </div>
            <div className="matched-vs">against</div>
            <div className="matched-item v3">
              <div className="fact-value">{pct(v3row.precision)}</div>
              <div className="fact-label">XGBoost v3 precision</div>
              <div className="fact-note">threshold {v3row.threshold.toFixed(4)}, recall {pct(v3row.recall)}</div>
            </div>
          </div>
          <p className="source">Source: {mr.source}.</p>
        </Card>
      </div>

      <div className="two-col">
        <Card title="Feature-group ablation: XGBoost v3"
              subtitle={`Change in validation PR-AUC when each group is removed and v3 retrained (full model ${fg.full_model_val_pr_auc.toFixed(4)}).`}>
          <DropBars testId="group-ablation" rows={fg.rows.map((r) => ({ label: r.group, value: r.pr_auc_drop,
            note: `${r.n_features_removed} feature(s) removed; validation PR-AUC ${r.val_pr_auc.toFixed(4)}` }))} />
          <p className="source">Source: {fg.source}.</p>
        </Card>
        <Card title="Weight ablation: scoring algorithm v1"
              subtitle={`Change in validation PR-AUC when each weight is set to zero (all six weights ${wa.full_val_pr_auc.toFixed(4)}).`}>
          <DropBars testId="weight-ablation" rows={wa.rows.map((r) => ({ label: `${r.label} (${r.weight_v1.toFixed(2)})`, value: r.pr_auc_drop,
            note: `validation PR-AUC without it ${r.val_pr_auc.toFixed(4)}` }))} />
          <p className="source">Source: {wa.source}.</p>
        </Card>
      </div>

      <Card title="All models" subtitle="Validation (2023) and test (2024 to 2025) ROC-AUC and PR-AUC, sorted by test PR-AUC.">
        <div className="table-wrap">
          <table className="data-table" data-testid="model-table">
            <thead>
              <tr><th>Model</th><th>Validation ROC-AUC</th><th>Validation PR-AUC</th><th>Test ROC-AUC</th><th>Test PR-AUC</th></tr>
            </thead>
            <tbody>
              {sortedModels.map((m) => (
                <tr key={m.model} className={m.label === "XGBoost v3" ? "highlight" : undefined}>
                  <td>{m.label}</td>
                  <td>{m.validation_roc_auc.toFixed(4)}</td><td>{m.validation_pr_auc.toFixed(4)}</td>
                  <td>{m.test_roc_auc.toFixed(4)}</td><td className="strong">{m.test_pr_auc.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="source">Source: {models.source}.</p>
      </Card>
    </div>
  );
}

// --- Explanations page -------------------------------------------------------------

function ImportanceBars({ rows }) {
  const max = Math.max(...rows.map((r) => r.mean_abs_shap));
  return (
    <div className="bar-chart importance" data-testid="importance">
      {rows.map((r) => (
        <div className="bar-row" key={r.feature}>
          <div className="bar-label">{capitalise(r.label)}</div>
          <div className="bar-track">
            <div className="bar ours" style={{ width: `${(r.mean_abs_shap / max) * 84}%` }} />
            <span className="bar-value" style={{ left: `calc(${(r.mean_abs_shap / max) * 84}% + 10px)` }}>{r.mean_abs_shap.toFixed(3)}</span>
          </div>
        </div>
      ))}
    </div>
  );
}

function LimitationText({ item }) {
  const n = item.numbers;
  if (item.key === "age") {
    const dates = n.reference_dates;
    return (
      <p>
        Age is the number of days from publication to the end of the CVE&apos;s own split ({dates.train} for train,
        {" "}{dates.validation} for validation, {dates.test} for test), not to the date it was scored, so it partly
        encodes which split a CVE is in. In the training split age and the KEV label are uncorrelated (Pearson r
        {" "}{n.train_pearson_r.toFixed(3)}; KEV rate {n.train_decile_kev_rate_min_pct.toFixed(2)}% to
        {" "}{n.train_decile_kev_rate_max_pct.toFixed(2)}% across age deciles), yet age ranks #{n.mean_abs_shap_rank} by
        mean |SHAP| and removing it lowers validation PR-AUC by {n.val_pr_auc_drop.toFixed(4)}.
      </p>
    );
  }
  if (item.key === "internet_exposure") {
    return (
      <p>
        Internal-only assets get a higher estimate than Internet-facing ones, the opposite of the expected direction:
        mean SHAP value {signed(n.mean_shap_internal_only, 4)} for Internal-only against
        {" "}{signed(n.mean_shap_internet_facing, 4)} for Internet-facing ({n.sample_rows.toLocaleString("en-GB")}-row
        sample). The factor is simulated and its effect is small; the direction should not be read as a finding about
        real exposure.
      </p>
    );
  }
  return (
    <p>
      NVD data is fetched as it stands today, and older CVEs that NVD re-analysed, which KEV listing tends to
      trigger, carry a CVSS 3.1 vector. In the training split, CVSS 3.0 rows have {n.train_v30_kev_positive} KEV-positive
      {" "}of {n.train_v30_rows.toLocaleString("en-GB")}, against {n.train_v31_kev_positive.toLocaleString("en-GB")} of
      {" "}{n.train_v31_rows.toLocaleString("en-GB")} for CVSS 3.1. Retraining v3 without it moves test PR-AUC from
      {" "}{n.test_pr_auc_with.toFixed(4)} to {n.test_pr_auc_without.toFixed(4)}.
    </p>
  );
}

// The dissertation figures carry their own printed title; the card already has
// one, so the title band (cropPct of the image width, measured from the files)
// is hidden rather than editing the figure files.
function CroppedFigure({ src, cropPct, alt }) {
  return (
    <div className="figure">
      <img src={src} alt={alt} style={{ marginTop: `-${cropPct}%` }} />
    </div>
  );
}

function ExplanationsPage() {
  const { data, error } = useJson("/api/explanations");
  if (error) return <div className="error">Could not load the explanations: {error}</div>;
  if (!data) return <p className="muted">Loading…</p>;
  const { global_importance: gi, figures, limitations } = data;
  return (
    <div className="analysis">
      <div className="two-col">
        <Card title="Global importance: XGBoost v3"
              subtitle={`Mean absolute SHAP value per feature, ${gi.sample_rows.toLocaleString("en-GB")}-row sample across all splits (seed 42).`}>
          <ImportanceBars rows={gi.rows} />
          <p className="source">Source: {gi.source}.</p>
        </Card>
        <Card title="SHAP beeswarm"
              subtitle={`Each dot is one CVE in the same ${gi.sample_rows.toLocaleString("en-GB")}-row sample; horizontal position is its SHAP value in log-odds; colour is the feature's value (red high, blue low, grey for categorical features).`}>
          <div className="figure">
            <img src={figures.beeswarm.url} alt="SHAP beeswarm summary for XGBoost v3" />
          </div>
          <p className="source">Source: {figures.beeswarm.source}.</p>
        </Card>
      </div>
      <div className="two-col">
        <Card title="Internet exposure dependence" subtitle="SHAP value of internet exposure for each CVE in the sample, by its value.">
          <CroppedFigure src={figures.internet_exposure_dependence.url} cropPct={6.5} alt="SHAP dependence plot for internet exposure" />
          <p className="source">Source: {figures.internet_exposure_dependence.source}.</p>
        </Card>
        <Card title="Limitations of these explanations" className="notice limitations" id="limitations">
          <ol className="limitation-list">
            {limitations.map((item) => (
              <li key={item.key} data-testid={`limitation-${item.key}`}>
                <strong>{item.title}.</strong>
                <LimitationText item={item} />
                <p className="source">Sources: {item.sources.join(", ")}.</p>
              </li>
            ))}
          </ol>
        </Card>
      </div>
    </div>
  );
}

// --- Scoring weights playground ----------------------------------------------------

const WEIGHT_FIELDS = [
  { key: "epss_score", label: "EPSS score" },
  { key: "cvss_base_score", label: "CVSS base score" },
  { key: "internet_exposure", label: "Internet exposure" },
  { key: "system_criticality", label: "System criticality" },
  { key: "firewall_depth", label: "Firewall depth (inverse)" },
  { key: "vulnerability_age", label: "Vulnerability age" },
];
const EXPLORATORY_LABEL = "Exploratory: values here are not part of the dissertation’s reported evaluation.";

function PlaygroundPage() {
  const [weights, setWeights] = useState(null);
  const [defaults, setDefaults] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);
  const [elapsed, setElapsed] = useState(null);

  useEffect(() => {
    fetchJson("/api/playground/defaults").then((d) => { setDefaults(d.weights); setWeights(d.weights); }).catch((e) => setError(e.message));
  }, []);

  // Re-score after the sliders have been still for 300 ms; a newer change
  // aborts the request in flight so only the latest weights are shown.
  useEffect(() => {
    if (!weights) return undefined;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      const started = performance.now();
      setLoading(true);
      fetch("/api/playground", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ weights }),
        signal: controller.signal,
      })
        .then((r) => (r.ok ? r.json() : r.json().then((b) => Promise.reject(new Error(b.detail || `Request failed (${r.status})`)))))
        .then((d) => { setResult(d); setError(null); setElapsed(Math.round(performance.now() - started)); })
        .catch((e) => { if (e.name !== "AbortError") setError(e.message); })
        .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    }, 300);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [weights]);

  const isDefault = weights && defaults && WEIGHT_FIELDS.every((f) => weights[f.key] === defaults[f.key]);
  return (
    <div className="analysis">
      <div className="exploratory-banner" data-testid="exploratory-label">{EXPLORATORY_LABEL}</div>
      <div className="playground-grid">
        <Card title="Scoring algorithm weights" subtitle="Starts at the v2 weights. Weights are relative: each CVE's score divides by the total weight of its non-missing factors, so they need not sum to 1.">
          {weights && WEIGHT_FIELDS.map((f) => (
            <div className="slider-row" key={f.key}>
              <label htmlFor={`w-${f.key}`}>{f.label}</label>
              <input id={`w-${f.key}`} type="range" min="0" max="1" step="0.01" value={weights[f.key]}
                     onChange={(e) => setWeights({ ...weights, [f.key]: Number(e.target.value) })} />
              <span className="slider-value">{weights[f.key].toFixed(2)}</span>
              <span className="slider-default muted">v2 {defaults[f.key].toFixed(2)}</span>
            </div>
          ))}
          <div className="button-row">
            <button className="ghost" onClick={() => setWeights(defaults)} disabled={isDefault}>Reset to v2 weights</button>
            <span className="muted">{loading ? "Re-scoring…" : elapsed != null && result ? `Re-scored ${result.n_rows.toLocaleString("en-GB")} test CVEs in ${elapsed} ms` : ""}</span>
          </div>
        </Card>
        <Card title="Test-split result" subtitle="Scored with src/scoring_algorithm.py and evaluated as in src/evaluate_scoring_algorithm.py.">
          {error && <div className="error">{error}</div>}
          {result && (
            <>
              <div className="facts compact" data-testid="playground-metrics">
                <div className="fact">
                  <div className="fact-value" data-testid="pg-pr-auc">{result.test_pr_auc.toFixed(4)}</div>
                  <div className="fact-label">Test PR-AUC</div>
                  <div className="fact-note">v2 {result.default_test_pr_auc.toFixed(4)}, change {signed(displayedChange(result.default_test_pr_auc, result.test_pr_auc, 4), 4)}</div>
                </div>
                <div className="fact">
                  <div className="fact-value" data-testid="pg-roc-auc">{result.test_roc_auc.toFixed(4)}</div>
                  <div className="fact-label">Test ROC-AUC</div>
                  <div className="fact-note">v2 {result.default_test_roc_auc.toFixed(4)}, change {signed(displayedChange(result.default_test_roc_auc, result.test_roc_auc, 4), 4)}</div>
                </div>
                <div className="fact">
                  <div className="fact-value">{result.kev_in_top}</div>
                  <div className="fact-label">KEV-positive in top 20</div>
                  <div className="fact-note">v2 {result.default_kev_in_top}</div>
                </div>
              </div>
              <p className="source">The v2 weights reproduce the scoring algorithm v2 test row in results/baseline_comparison.csv.</p>
            </>
          )}
        </Card>
      </div>
      {result && (
        <Card title="Top 20 test-split CVEs under these weights" subtitle="Rank change is against the same CVE's rank under the v2 weights. Click a row to open it.">
          <div className="table-wrap">
            <table className="ranked" data-testid="playground-top">
              <thead>
                <tr><th>Rank</th><th>v2 rank</th><th>Change</th><th>CVE</th><th>Severity</th><th>EPSS</th><th>Score</th><th>v2 score</th><th>In KEV</th></tr>
              </thead>
              <tbody className={loading ? "loading" : undefined}>
                {result.top.map((r) => {
                  const move = r.default_rank - r.rank;
                  return (
                    <tr key={r.cve_id} onClick={() => go(`/cve/${r.cve_id}`)} title={`Open ${r.cve_id}`}>
                      <td>{r.rank}</td>
                      <td className="muted">{r.default_rank.toLocaleString("en-GB")}</td>
                      <td className={move > 0 ? "up" : move < 0 ? "down" : "muted"}>{move === 0 ? "same" : `${move > 0 ? "up" : "down"} ${Math.abs(move).toLocaleString("en-GB")}`}</td>
                      <td className="mono">{r.cve_id}</td>
                      <td><SeverityChip band={r.severity_band} /></td>
                      <td>{fixed(r.epss_score, 3)}</td>
                      <td className="strong">{fixed(r.risk_score, 1)}</td>
                      <td className="muted">{fixed(r.default_risk_score, 1)}</td>
                      <td><KevBadge inKev={r.kev_label} /></td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
}

// --- Batch scoring -------------------------------------------------------------------

const BATCH_LIMIT = 500;

function BatchPage() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);

  async function post(url) {
    const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
    if (!r.ok) {
      const body = await r.json().catch(() => ({}));
      throw new Error(body.detail || `Request failed (${r.status})`);
    }
    return r;
  }

  async function score() {
    setLoading(true);
    try {
      setResult(await (await post("/api/batch")).json());
      setError(null);
    } catch (e) {
      setError(e.message);
      setResult(null);
    } finally {
      setLoading(false);
    }
  }

  async function download() {
    try {
      const blob = await (await post("/api/batch/csv")).blob();
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "batch_scores.csv";
      a.click();
      URL.revokeObjectURL(a.href);
    } catch (e) {
      setError(e.message);
    }
  }

  function readFile(e) {
    const file = e.target.files[0];
    if (file) file.text().then(setText);
  }

  return (
    <div className="analysis">
      <Card title="Batch scoring" subtitle={`Paste CVE IDs, or load a text or CSV file; IDs are found anywhere in it (up to ${BATCH_LIMIT}). Each is scored by XGBoost v3 and scoring algorithm v2 under its simulated context.`}>
        <textarea id="batch-input" className="batch-input" rows={6} value={text} onChange={(e) => setText(e.target.value)}
                  placeholder={"CVE-2021-44228\nCVE-2021-34527, CVE-2017-0144"} />
        <div className="button-row">
          <button className="primary" onClick={score} disabled={loading || !text.trim()}>{loading ? "Scoring…" : "Score"}</button>
          <label className="ghost file-button">
            Load file
            <input type="file" accept=".csv,.txt,text/csv,text/plain" onChange={readFile} />
          </label>
          <button className="ghost" onClick={() => setText(EXAMPLE_BATCH.join("\n"))}>Use the six demo CVEs</button>
          {result && result.items.length > 0 && <button className="ghost" onClick={download}>Download CSV</button>}
        </div>
        {error && <div className="error">{error}</div>}
      </Card>
      {result && (
        <Card title={`${result.items.length} scored, ranked by P(KEV)`}
              subtitle="Narratives in batch mode are the template only; no LLM is called."
              actions={<div className="match-count">{result.n_requested} ID{result.n_requested === 1 ? "" : "s"} found</div>}>
          {result.unknown.length > 0 && (
            <div className="unknown" data-testid="batch-unknown">
              <strong>Not in the dataset ({result.unknown.length}):</strong> {result.unknown.join(", ")}.
              <span className="muted"> The dataset holds non-rejected NVD CVEs published 2016 to 2025.</span>
            </div>
          )}
          <div className="table-wrap">
            <table className="ranked batch" data-testid="batch-table">
              <thead>
                <tr><th>Rank</th><th>CVE</th><th>Split</th><th>P(KEV)</th><th>Score v2</th><th>Severity</th><th>In KEV</th><th>Top three SHAP drivers</th></tr>
              </thead>
              <tbody>
                {result.items.map((r) => (
                  <tr key={r.cve_id}>
                    <td>{r.rank}</td>
                    <td className="mono"><a href={`#/cve/${r.cve_id}`}>{r.cve_id}</a></td>
                    <td>{r.split}</td>
                    <td className="strong">{fixed(r.predicted_probability, 3)}</td>
                    <td>{fixed(r.risk_score_v2, 1)}</td>
                    <td><SeverityChip band={r.severity_band} /></td>
                    <td><KevBadge inKev={r.kev_label} /></td>
                    <td className="drivers">
                      {r.top_drivers.map((d) => (
                        <span key={d.label} className={`driver ${d.shap_value >= 0 ? "pos" : "neg"}`}>
                          {capitalise(d.label)} ({formatValue(d.feature_value, d.feature)}) {signed(d.shap_value, 2)}
                        </span>
                      ))}
                      <details><summary>Template narrative</summary><p>{r.narrative}</p></details>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
}

const EXAMPLE_BATCH = ["CVE-2021-44228", "CVE-2021-34527", "CVE-2017-0144", "CVE-2019-0708", "CVE-2020-1472", "CVE-2024-4577"];

// --- App shell ---------------------------------------------------------------------

const NAV = [
  { page: "overview", label: "Overview", path: "/overview" },
  { page: "cve", label: "CVE detail", path: "/cve" },
  { page: "ranked", label: "Ranked list", path: "/ranked" },
  { page: "evaluation", label: "Evaluation", path: "/evaluation" },
  { page: "explanations", label: "Explanations", path: "/explanations" },
  { page: "playground", label: "Weights playground", path: "/playground" },
  { page: "batch", label: "Batch", path: "/batch" },
];

export default function App() {
  const route = useRoute();
  const [overview, setOverview] = useState(null);
  const [overviewError, setOverviewError] = useState(null);
  const [contextOptions, setContextOptions] = useState(null);
  const lastCve = useRef(null);
  if (route.page === "cve" && route.cveId) lastCve.current = route.cveId;

  useEffect(() => {
    fetchJson("/api/overview").then(setOverview).catch((e) => setOverviewError(e.message));
    fetchJson("/api/context-options").then(setContextOptions).catch(() => setContextOptions(null));
  }, []);

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand" onClick={() => go("/overview")}>
            <div className="brand-title">Explainable Vulnerability Prioritisation</div>
            <div className="brand-subtitle">MSc AI and ML, University of Portsmouth, demonstration prototype</div>
          </div>
          <nav className="nav">
            {NAV.map((n) => (
              <button
                key={n.page}
                className={route.page === n.page ? "nav-item active" : "nav-item"}
                onClick={() => go(n.page === "cve" && lastCve.current ? `/cve/${lastCve.current}` : n.path)}
              >
                {n.label}
              </button>
            ))}
          </nav>
        </div>
      </header>
      <main className="page">
        {route.page === "overview" && <OverviewPage overview={overview} error={overviewError} />}
        {route.page === "cve" && (
          <CvePage cveId={route.cveId} threshold={overview?.triage_threshold?.value} contextOptions={contextOptions} />
        )}
        {route.page === "ranked" && <RankedPage />}
        {route.page === "evaluation" && <EvaluationPage />}
        {route.page === "explanations" && <ExplanationsPage />}
        {route.page === "playground" && <PlaygroundPage />}
        {route.page === "batch" && <BatchPage />}
      </main>
      <footer className="site-footer">
        <div className="site-footer-inner">
          <p>This product uses the NVD API but is not endorsed or certified by the NVD.</p>
          <p>
            EPSS scores from FIRST, <a href="https://www.first.org/epss">https://www.first.org/epss</a>
          </p>
          <p>
            Known Exploited Vulnerabilities catalogue from CISA,{" "}
            <a href="https://www.cisa.gov/known-exploited-vulnerabilities-catalog">
              https://www.cisa.gov/known-exploited-vulnerabilities-catalog
            </a>
            , released under CC0 1.0
          </p>
        </div>
      </footer>
    </div>
  );
}
