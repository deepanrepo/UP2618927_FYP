"""Two data-exploration figures for the report, in the style of
results/figures_final/untitled/ (no title inside the image, every text at
least 9 pt when printed 15 cm wide; see print_size.py).

    E1  KEV rate by publication year, 2016 to 2025, with the train,
        validation and test periods shaded and each split's overall rate
        (from results/split_summary.csv) drawn across its period
    E2  historical EPSS availability by split: per cent of records with an
        EPSS score from the snapshot nearest publication + 30 days, for all
        records and for KEV positives

Both read data/processed/features.parquet (the committed modelling dataset,
which the full-pipeline notebook rebuilds identically from the raw data).

    python src/generate_data_exploration_figures.py

Output: results/figures_final/snippets/E1.png, E2.png (300 dpi)
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_final_figures import FONT_FAMILY
from print_size import save_legible

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "features.parquet"
SPLIT_SUMMARY = ROOT / "results" / "split_summary.csv"
OUT_DIR = ROOT / "results" / "figures_final" / "snippets"
DPI = 300
FS = 10

C_BAR, C_KEV, C_EDGE = "#2C4A6E", "#B5651D", "#333333"
SPLITS = [("train", "Train", 2016, 2022, "#E3ECF5"),
          ("validation", "Validation", 2023, 2023, "#FBEBD9"),
          ("test", "Test", 2024, 2025, "#E5F1E3")]


def kev_rate_by_year(df):
    year = df["published_date"].dt.year
    out = df.groupby(year)["kev_label"].agg(n_records="size", kev_positive="sum")
    out["kev_rate_pct"] = out["kev_positive"] / out["n_records"] * 100
    out.index.name = "year"
    return out


def epss_availability(df):
    rows = []
    for split, label, *_ in SPLITS:
        sub = df[df["split"] == split]
        kev = sub[sub["kev_label"] == 1]
        rows.append({"split": split, "label": label,
                     "n_records": len(sub), "with_epss": int(sub["epss_score"].notna().sum()),
                     "n_kev": len(kev), "kev_with_epss": int(kev["epss_score"].notna().sum())})
    out = pd.DataFrame(rows).set_index("split")
    out["all_pct"] = out["with_epss"] / out["n_records"] * 100
    out["kev_pct"] = out["kev_with_epss"] / out["n_kev"] * 100
    return out


def style():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": FONT_FAMILY, "font.size": FS,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})


def figure_e1(rates, split_summary):
    fig, ax = plt.subplots(figsize=(6.3, 3.5))
    top = rates["kev_rate_pct"].max() * 1.32
    for split, label, start, end, colour in SPLITS:
        ax.axvspan(start - 0.5, end + 0.5, color=colour, zorder=0, linewidth=0)
        name = f"{label}\n{start}" if start == end else f"{label}\n{start}-{end}"
        ax.text((start + end) / 2, top * 0.985, name, ha="center", va="top", fontsize=FS - 0.5,
                color="#333333", linespacing=1.15)
        rate = split_summary.loc[split, "kev_rate_pct"]
        ax.plot([start - 0.42, end + 0.42], [rate, rate], color=C_KEV, linestyle="--", linewidth=1.3, zorder=4)
    ax.bar(rates.index, rates["kev_rate_pct"], width=0.62, color=C_BAR, edgecolor=C_EDGE, linewidth=0.6,
           zorder=3)
    for year, rate in rates["kev_rate_pct"].items():
        ax.text(year, rate + top * 0.012, f"{rate:.2f}", ha="center", va="bottom", fontsize=FS - 0.5,
                color="#222222", zorder=5)
    ax.set_xlim(2015.5, 2025.5)
    ax.set_ylim(0, top)
    ax.set_xticks(rates.index)
    ax.set_xticklabels([str(y) for y in rates.index], fontsize=FS - 0.5)
    ax.tick_params(axis="y", labelsize=FS - 0.5)
    ax.set_xlabel("Publication year", fontsize=FS + 0.5)
    ax.set_ylabel("KEV rate (% of CVEs)", fontsize=FS + 0.5)
    ax.grid(axis="y", linestyle=":", color="#BBBBBB", linewidth=0.7, zorder=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [Patch(facecolor=C_BAR, edgecolor=C_EDGE, label="KEV rate of the year"),
               plt.Line2D([], [], color=C_KEV, linestyle="--", linewidth=1.3, label="KEV rate of the split")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False,
              fontsize=FS - 0.5)
    fig.tight_layout()
    return fig


def figure_e2(avail):
    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    x = range(len(avail))
    width = 0.36
    groups = [("all_pct", "All records", C_BAR, -width / 2), ("kev_pct", "KEV positives", C_KEV, width / 2)]
    for col, label, colour, offset in groups:
        xs = [i + offset for i in x]
        ax.bar(xs, avail[col], width=width, color=colour, edgecolor=C_EDGE, linewidth=0.6, label=label, zorder=3)
        for xi, v in zip(xs, avail[col]):
            ax.text(xi, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=FS - 0.5, color="#222222")
    ticks = [f"{row.label}\n{row.n_records:,} records, {row.n_kev:,} KEV" for row in avail.itertuples()]
    ax.set_xticks(list(x))
    ax.set_xticklabels(ticks, fontsize=FS - 0.5)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.tick_params(axis="y", labelsize=FS - 0.5)
    ax.set_ylabel("Records with a historical\nEPSS score (%)", fontsize=FS + 0.5)
    ax.grid(axis="y", linestyle=":", color="#BBBBBB", linewidth=0.7, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False, fontsize=FS - 0.5)
    fig.tight_layout()
    return fig


def main():
    style()
    df = pd.read_parquet(FEATURES, columns=["published_date", "split", "kev_label", "epss_score"])
    split_summary = pd.read_csv(SPLIT_SUMMARY).set_index("split")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rates = kev_rate_by_year(df)
    print(rates.to_string())
    fig = figure_e1(rates, split_summary)
    print(save_legible(fig, OUT_DIR / "E1.png", dpi=DPI, bbox_inches="tight", pad_inches=0.05))
    plt.close(fig)

    avail = epss_availability(df)
    print(avail.to_string())
    fig = figure_e2(avail)
    print(save_legible(fig, OUT_DIR / "E2.png", dpi=DPI, bbox_inches="tight", pad_inches=0.05))
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
