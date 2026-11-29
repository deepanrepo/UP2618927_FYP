"""Save a matplotlib figure so that its text is legible when the PNG is
printed at a given width (default 15 cm), and report the printed size of
every axis label and tick label.

Printed size of a text = its font size x (print width / saved image width).
The saved width is read back from the PNG, so bbox_inches="tight" cropping
is accounted for. Texts below the minimum are enlarged and the figure is
saved again, up to a few rounds; no text, data or layout element is removed.
"""

from matplotlib.text import Text
from PIL import Image

CM_PER_INCH = 2.54


def _texts(fig):
    """Visible, non-empty Text artists, tagged with what they are."""
    tagged = {}
    for ax in fig.axes:
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            tagged[id(t)] = (t, "tick label")
        for t in (ax.xaxis.label, ax.yaxis.label):
            tagged[id(t)] = (t, "axis label")
    for t in fig.findobj(Text):
        if id(t) not in tagged:
            tagged[id(t)] = (t, "other text")
    return [(t, kind) for t, kind in tagged.values() if t.get_visible() and t.get_text().strip()]


def printed_sizes(fig, png_path, dpi, print_cm=15.0):
    width_in = Image.open(png_path).size[0] / dpi
    factor = (print_cm / CM_PER_INCH) / width_in
    return width_in, [(t.get_text(), kind, t.get_fontsize() * factor) for t, kind in _texts(fig)]


def save_legible(fig, path, dpi=300, min_pt=9.0, print_cm=15.0, margin=0.2, rounds=4, **savefig_kw):
    """Save fig at path; enlarge any text that would print below min_pt.
    Returns a summary dict for the report."""
    for _ in range(rounds):
        fig.savefig(path, dpi=dpi, **savefig_kw)
        width_in, sizes = printed_sizes(fig, path, dpi, print_cm)
        factor = (print_cm / CM_PER_INCH) / width_in
        small = [(t, kind) for t, kind in _texts(fig) if t.get_fontsize() * factor < min_pt]
        if not small:
            break
        for t, _ in small:
            t.set_fontsize((min_pt + margin) / factor)
    width_in, sizes = printed_sizes(fig, path, dpi, print_cm)
    axis_tick = [s for s in sizes if s[1] in ("tick label", "axis label")]
    summary = {
        "path": str(path),
        "saved_width_in": round(width_in, 2),
        "min_axis_or_tick_pt": round(min(s[2] for s in axis_tick), 2) if axis_tick else None,
        "min_any_text_pt": round(min(s[2] for s in sizes), 2),
        "n_axis_or_tick_texts": len(axis_tick),
    }
    assert all(s[2] >= min_pt - 1e-6 for s in sizes), (path, [s for s in sizes if s[2] < min_pt])
    return summary
