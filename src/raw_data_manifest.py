"""Manifest of the raw NVD, EPSS and KEV downloads (data/raw/, not committed,
about 1.8 GB): one row per file with its source version or snapshot, the
release or score date where the file states one, the download date, size,
SHA-256 and the source URL pattern, so a copy of the raw data can be checked
against the files this project used.

    NVD   one JSON list per publication window (fetch_nvd.py). The API returns
          records as they stand at query time; the files carry no version, so
          the snapshot is the download date.
    EPSS  monthly snapshots (fetch_epss_historical.py) and the current scores
          (fetch_epss.py); the model version and score date come from the
          file's header line where it has one (the 2021 files have none).
    KEV   the CISA catalogue (fetch_kev.py); catalogVersion, dateReleased and
          count come from the file itself.
The download date is the file's modification time (the fetch scripts write
each file once and never touch it again).

    python src/raw_data_manifest.py

Output: results/raw_data_manifest.csv
"""

import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

OUT_PATH = config.ROOT_DIR / "results" / "raw_data_manifest.csv"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def epss_header(path):
    with open(path, "r", encoding="utf-8") as f:
        first = f.readline().strip()
    m = re.match(r"#model_version:([^,]+),score_date:(\S+)", first)
    return (m.group(1), m.group(2)[:10]) if m else ("", "")


def describe(path):
    name = path.name
    if path.parent == config.NVD_RAW_DIR:
        m = re.match(r"nvd_(\d{4})_(\d{2})(\d{2})_(\d{2})(\d{2})\.json$", name)
        y = m.group(1)
        records = len(json.loads(path.read_text(encoding="utf-8")))
        return {"source": "NVD CVE API 2.0",
                "version_or_snapshot": f"published {y}-{m.group(2)}-{m.group(3)} to {y}-{m.group(4)}-{m.group(5)}; "
                                       "records as at download",
                "release_or_score_date": "", "records": records,
                "url_pattern": f"{config.NVD_BASE_URL}?pubStartDate=<window start>&pubEndDate=<window end>"
                               "&resultsPerPage=2000&startIndex=<n>"}
    if path.parent == config.EPSS_HISTORICAL_DIR:
        version, score_date = epss_header(path)
        date = re.search(r"(\d{4}-\d{2}-\d{2})", name).group(1)
        return {"source": "EPSS (FIRST.org) monthly snapshot",
                "version_or_snapshot": f"snapshot {date}" + (f"; model {version}" if version else "; no header"),
                "release_or_score_date": score_date or date, "records": "",
                "url_pattern": config.EPSS_HISTORICAL_URL_TEMPLATE.replace("{date}", "<YYYY-MM-DD>")
                               + " (stored decompressed)"}
    if path.parent == config.EPSS_RAW_DIR:
        target = path.with_suffix("") if path.suffix == ".gz" else path
        version, score_date = epss_header(target)
        return {"source": "EPSS (FIRST.org) current scores",
                "version_or_snapshot": f"model {version}" + (" (compressed download)" if path.suffix == ".gz"
                                                             else " (decompressed)"),
                "release_or_score_date": score_date, "records": "", "url_pattern": config.EPSS_URL}
    if path.parent == config.KEV_RAW_DIR:
        cat = json.loads(path.read_text(encoding="utf-8"))
        return {"source": "CISA Known Exploited Vulnerabilities catalogue",
                "version_or_snapshot": f"catalogVersion {cat['catalogVersion']}",
                "release_or_score_date": cat["dateReleased"][:10], "records": cat["count"],
                "url_pattern": config.KEV_URL}
    raise ValueError(f"unexpected raw file {path}")


def main():
    files = sorted(p for p in config.RAW_DIR.rglob("*") if p.is_file())
    rows = []
    for p in files:
        rows.append({"file": p.relative_to(config.ROOT_DIR).as_posix(), **describe(p),
                     "download_date": dt.datetime.fromtimestamp(p.stat().st_mtime).date().isoformat(),
                     "size_bytes": p.stat().st_size, "sha256": sha256(p)})
    out = pd.DataFrame(rows)[["file", "source", "version_or_snapshot", "release_or_score_date", "download_date",
                              "records", "size_bytes", "sha256", "url_pattern"]]
    out.to_csv(OUT_PATH, index=False)
    print(out.groupby("source").agg(files=("file", "size"), size_mb=("size_bytes", lambda s: s.sum() / 1e6),
                                    first_download=("download_date", "min"), last_download=("download_date", "max")))
    print(f"{len(out)} files, {out['size_bytes'].sum() / 1e9:.2f} GB -> {OUT_PATH}")


if __name__ == "__main__":
    main()
