# Figures and numbers for the report's Data section (Section 2).
#
# Run from the repository root or from notebooks/:  uv run python notebooks/make_report_figures.py
#
# Saves figures/report_target_distribution.png (Fig. 2) and prints the numbers quoted in
# Section 2: Table 1 (cleaning steps), Table 2 (splits), the outage check and the target
# statistics. Fig. 1 (calls per shift by month, with and without the two referral codes) is
# figures/four_years.png from data_clean.ipynb.
#
# Table 1's first rows and the outage check need the raw export
# data/Seattle_Real_Time_Fire_911_Calls_20261029.csv (not in git, see the README). Without it,
# those parts are skipped and the rest still runs from data/station_shift_counts.csv.
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from cv_utils import GAP_SHIFTS  # noqa: E402  two-shift gap between training and a forecast

RAW = ROOT / "data/Seattle_Real_Time_Fire_911_Calls_20261029.csv"
START, END = pd.Timestamp("2022-01-01 08:00"), pd.Timestamp("2026-10-29 08:00")
STOPPED = ["Triaged Incident", "Nurseline/AMR"]
FIG_DIR = ROOT / "figures"

counts = pd.read_csv(ROOT / "data/station_shift_counts.csv", parse_dates=["ShiftDate"])
usable = counts[~counts["Masked"]]


def show(title, table):
    print(f"\n{title}")
    print(table.to_string(index=False))


# ---- Table 1: cleaning steps (same rules as data_clean.ipynb) ----
steps = []
if RAW.exists():
    raw = pd.read_csv(RAW, usecols=["Type", "Datetime", "Latitude", "Longitude"])
    steps.append(("Raw export, 2003-2026", len(raw)))
    raw["Datetime"] = pd.to_datetime(raw["Datetime"], format="mixed", errors="coerce")
    raw = raw[(raw["Datetime"] >= START) & (raw["Datetime"] < END)]
    steps.append(("Keep Jan 1, 2022 - Oct 29, 2026", len(raw)))
    groups = pd.read_csv(ROOT / "data/sfd_type_mapping.csv").set_index("type")["model_group"]
    raw = raw[raw["Type"].map(groups).ne("drop")]
    steps.append(("Drop TEST and Fast Back Up", len(raw)))
    raw = raw.dropna(subset=["Latitude", "Longitude"])
    steps.append(("Drop calls without coordinates", len(raw)))
else:
    print(f"{RAW.name} not found: Table 1 starts at the two referral codes, no outage check.")
# the station table already has the two referral codes removed
steps.append(("Drop Triaged Incident and Nurseline/AMR", int(counts["calls"].sum())))
steps.append(("Leave out outage shifts (2.4)", int(usable["calls"].sum())))
t1 = pd.DataFrame(steps, columns=["Step", "Calls kept"])
t1["Removed"] = (-t1["Calls kept"].diff()).astype("Int64")
show("Table 1. Cleaning steps", t1)

# ---- Outage check (Section 2.4): empty citywide hours against chance ----
if RAW.exists():
    hours = pd.date_range(START, END, freq="h", inclusive="left")
    # outages are found before the referral codes are removed, as in data_clean.ipynb
    hourly = raw.groupby(raw["Datetime"].dt.floor("h")).size().reindex(hours, fill_value=0)
    # the hour that does not exist on the spring daylight-saving day is not an outage
    missing_hour = hours.tz_localize(
        "America/Los_Angeles", nonexistent="NaT", ambiguous=np.zeros(len(hours), bool)
    ).isna()
    hourly = hourly[~missing_hour]
    empty = hourly == 0
    by_hour = hourly[~empty].groupby(hourly[~empty].index.hour).mean()
    # expected empty hours if each hour of the day were Poisson with its own mean
    expected = (np.exp(-by_hour) * (len(hourly) / 24)).sum()
    runs = (empty != empty.shift()).cumsum()[empty].value_counts()
    daytime = empty[empty].index.hour.isin(range(9, 22)).sum()
    print("\nOutage check (2.4)")
    print(f"  quietest hour of the day: {by_hour.idxmin()}:00, {by_hour.min():.1f} calls on average")
    print(f"  empty hours expected by chance: {expected:.1f}; found: {empty.sum()}")
    print(f"  runs: {len(runs)}, longest {runs.max()} hours; {daytime} empty hours between 9 AM and 10 PM")
masked = counts[counts["Masked"]]
print(f"  masked shifts: {masked['ShiftDate'].nunique()}, rows: {len(masked)} "
      f"({len(masked) / len(counts):.1%}); usable rows: {len(usable)}")

# ---- Table 2: splits (training stops GAP_SHIFTS before the test year) ----
test_start = pd.Timestamp("2026-01-01") + pd.Timedelta(days=GAP_SHIFTS)
splits = [
    ("Train: 2022-2024", usable["ShiftDate"] < "2025-01-01"),
    ("Validation: 2025", usable["ShiftDate"].between("2025-01-01", "2025-12-31")),
    (f"Test: {test_start:%b %d} - Oct 28, 2026", usable["ShiftDate"] >= test_start),
]
t2 = pd.DataFrame(
    [(name, usable.loc[sel, "ShiftDate"].nunique(), int(sel.sum())) for name, sel in splits],
    columns=["Set", "Usable shifts", "Rows"],
)
show("Table 2. Data splits", t2)

# ---- Target statistics (Section 2.5) ----
y = usable["calls"]
station = usable.groupby("Station")["calls"].agg(["mean", "var"])
ratio = station["var"] / station["mean"]
city = usable.groupby("ShiftDate")["calls"].sum()
print("\nTarget (2.5)")
print(f"  mean {y.mean():.2f}, median {y.median():.0f}, max {y.max()}, zero rows {(y == 0).mean():.1%}")
print(f"  citywide per shift: mean {city.mean():.0f}, SD {city.std():.0f}")
print(f"  station means {station['mean'].min():.1f} ({station['mean'].idxmin()}) to "
      f"{station['mean'].max():.1f} ({station['mean'].idxmax()})")
print(f"  variance-to-mean: pooled {y.var() / y.mean():.1f}; within a station "
      f"{ratio.min():.2f}-{ratio.max():.2f}, median {ratio.median():.2f}")

# ---- Fig. 2: target distribution and variance against mean ----
BLUE, INK, SOFT, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "xtick.color": SOFT,
    "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False,
})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.5, 1]})

# (a) share of rows at each count
share = y.value_counts().sort_index() / len(y) * 100
a.bar(share.index, share.values, width=0.85, color=BLUE, linewidth=0)
a.axvline(y.median(), color=INK, lw=1, ls=(0, (3, 2)))
top = a.get_ylim()[1]
a.text(y.median() + 1, top * 0.92, f"median {y.median():.0f}", color=INK, fontsize=8)
a.text(40, top * 0.62, f"mean {y.mean():.2f}\nzero-call rows {(y == 0).mean():.1%}\nmax {y.max()}",
       color=SOFT, fontsize=8)
a.set_xlim(-1, 80)
a.set_xlabel("Calls per station per shift")
a.set_ylabel("Share of rows (%)")
a.set_title(f"(a) Target distribution, {len(y):,} rows", loc="left", fontsize=9, color=INK)
a.grid(axis="y", color=GRID, lw=0.6)
a.set_axisbelow(True)

# (b) one dot per station; the dashed line is Poisson (variance = mean)
lim, ticks = [1, 70], [1, 2, 5, 10, 20, 50]
b.plot(lim, lim, color=SOFT, lw=1, ls=(0, (3, 2)))
b.text(12, 2.2, "dashed: Poisson\n(variance = mean)", color=SOFT, fontsize=7.5)
b.scatter(station["mean"], station["var"], s=16, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
b.set_xscale("log")
b.set_yscale("log")
b.set_xlim(lim)
b.set_ylim(lim)
b.set_xticks(ticks, [str(t) for t in ticks])
b.set_yticks(ticks, [str(t) for t in ticks])
b.minorticks_off()
b.set_xlabel("Station mean")
b.set_ylabel("Station variance")
b.set_title(f"(b) Variance vs mean, {len(station)} stations", loc="left", fontsize=9, color=INK)
b.grid(color=GRID, lw=0.6)
b.set_axisbelow(True)

fig.tight_layout()
FIG_DIR.mkdir(exist_ok=True)
out = FIG_DIR / "report_target_distribution.png"
fig.savefig(out, dpi=300)
print(f"\nSaved {out.relative_to(ROOT)}")

# ---- Combined figure for the report: (a) the two referral codes, (b) target, (c) variance ----
# One row of three panels, so Section 2 needs a single figure. Panel (a) needs the raw export.
if RAW.exists():
    raw["ShiftDate"] = (raw["Datetime"] - pd.Timedelta(hours=8)).dt.normalize()
    shift_days = counts.groupby("ShiftDate")["Masked"].first()
    good_days = shift_days.index[~shift_days.to_numpy()]
    kept = raw[raw["ShiftDate"].isin(good_days)]
    month = lambda d: d.groupby(d["ShiftDate"].dt.to_period("M")).size()
    n_days = pd.Series(good_days).groupby(pd.Series(good_days).dt.to_period("M")).size()
    with_codes = month(kept) / n_days
    without = month(kept[~kept["Type"].isin(STOPPED)]) / n_days
    ORANGE = "#f47230"

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw={"width_ratios": [1.25, 1.1, 0.8]})
    x = with_codes.index.to_timestamp()
    a.plot(x, with_codes.values, color=ORANGE, lw=1.6)
    a.plot(x, without.values, color=BLUE, lw=1.6)
    a.axvline(pd.Timestamp("2025-06-01"), color=SOFT, lw=1, ls=(0, (3, 2)))
    a.text(pd.Timestamp("2025-06-15"), 372, "codes end\nMay 31, 2025", color=SOFT, fontsize=7)
    a.text(pd.Timestamp("2022-02-01"), 365, "all calls", color=ORANGE, fontsize=7.5)
    a.text(pd.Timestamp("2022-09-01"), 256, "without the two codes", color=BLUE, fontsize=7.5)
    a.set_ylim(245, 395)
    a.set_ylabel("Calls per shift")
    a.set_title("(a) Citywide, monthly", loc="left", fontsize=9, color=INK)
    a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    a.grid(axis="y", color=GRID, lw=0.6)
    a.set_axisbelow(True)

    b.bar(share.index, share.values, width=0.85, color=BLUE, linewidth=0)
    b.axvline(y.median(), color=INK, lw=1, ls=(0, (3, 2)))
    b.text(y.median() + 2, share.max() * 0.95, f"median {y.median():.0f}", color=INK, fontsize=7)
    b.text(28, share.max() * 0.55, f"mean {y.mean():.2f}\nzeros {(y == 0).mean():.1%}", color=SOFT, fontsize=7)
    b.set_xlim(-1, 60)
    b.set_xlabel("Calls per station-shift")
    b.set_ylabel("Share of rows (%)")
    b.set_title("(b) Target", loc="left", fontsize=9, color=INK)
    b.grid(axis="y", color=GRID, lw=0.6)
    b.set_axisbelow(True)

    c.plot(lim, lim, color=SOFT, lw=1, ls=(0, (3, 2)))
    c.text(7, 1.4, "variance\n= mean", color=SOFT, fontsize=7)
    c.scatter(station["mean"], station["var"], s=12, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
    c.set_xscale("log")
    c.set_yscale("log")
    c.set_xlim(lim)
    c.set_ylim(lim)
    small = [1, 5, 20, 50]
    c.set_xticks(small, [str(t) for t in small])
    c.set_yticks(small, [str(t) for t in small])
    c.minorticks_off()
    c.set_xlabel("Station mean")
    c.set_ylabel("Station variance")
    c.set_title("(c) 34 stations", loc="left", fontsize=9, color=INK)
    c.grid(color=GRID, lw=0.6)
    c.set_axisbelow(True)

    fig.tight_layout(w_pad=1.2)
    out = FIG_DIR / "report_data_figure.png"
    fig.savefig(out, dpi=300)
    print(f"Saved {out.relative_to(ROOT)}")
