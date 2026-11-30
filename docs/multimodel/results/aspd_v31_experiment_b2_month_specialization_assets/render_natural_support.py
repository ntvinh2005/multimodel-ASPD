import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

source = json.loads(Path(sys.argv[1]).read_text())
labels = [
    ("written", "Day-first date"),
    ("written_code", "Day-first code"),
    ("month_first", "Month-first date"),
    ("bare_written", "Bare written label"),
    ("ranked_label", "Noncalendar ranked label"),
    ("iso", "ISO date"),
    ("iso_code", "Same-surface ISO code"),
    ("day_number", "Numeric day field"),
    ("bare_numeric", "Bare numeric label"),
]
months = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
values = np.array([[c["support"] for c in source["forms"][form]["by_month"]] for form, _ in labels])
fig, axis = plt.subplots(figsize=(10, 4.9), layout="constrained")
axis.imshow(values, cmap="Blues", vmin=0, vmax=10, interpolation="nearest", aspect="auto")
for i, row in enumerate(values):
    for j, n in enumerate(row):
        axis.text(j, i, str(n), ha="center", va="center", color="white" if n > 7 else "#162d45")
axis.set(
    xticks=np.arange(12),
    xticklabels=months,
    yticks=np.arange(len(labels)),
    yticklabels=[title for _, title in labels],
    title="Natural support for Gemma L14 Down/MID 27",
)
axis.set_xlabel("Number active per ten family pools")
axis.tick_params(length=0)
for spine in axis.spines.values():
    spine.set_visible(False)
fig.savefig(sys.argv[2], dpi=160)
