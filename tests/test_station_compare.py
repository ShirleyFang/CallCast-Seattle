"""Station comparison tests: the tables behind the Explore comparison charts, the average
station, the 3-station limit, and reading the clicked areas from the map.

Run: uv run python -m unittest discover -s tests -v
"""

import unittest

import numpy as np
import pandas as pd

from app_data import known_history, load_tables
from text_blocks import plain
from chart_theme import (
    DAY_STOPS, PANEL_BG, ROSE_LINE, STATION_COLORS, STATION_EDGES, UNPICKED_BAR, UNPICKED_EDGE,
    history_line_chart, mix,
)
from station_areas import AREA_LAYER_ID, area_selection, selected_stations
from station_compare import (
    AVERAGE,
    CALL_TYPES,
    CITY,
    CITY_COLOR,
    COLORS,
    MAX_COMPARE,
    average_station,
    category_chart,
    category_means,
    category_shares,
    citywide,
    monthly,
    monthly_means,
    only_type,
    station_bar_chart,
    station_color,
    station_means,
    station_shares,
    stacked_trend_chart,
    type_trend,
    summary,
    trend,
    trend_chart,
    weekday_chart,
    weekday_means,
)

PICKED = ["SFD 10", "SFD 2", "SFD 41"]


class CompareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.counts, _ = load_tables()
        # Planning Oct 24: finished shifts through Oct 21, no missing-data shifts.
        cls.history = known_history(cls.counts, "2026-10-24")

    def test_up_to_three_stations(self):
        self.assertEqual(MAX_COMPARE, 3)
        self.assertEqual(len(COLORS), MAX_COMPARE)

    def test_average_station_is_citywide_over_34(self):
        avg = average_station(self.history).set_index("ShiftDate")
        city = self.history.groupby("ShiftDate").calls.sum()
        np.testing.assert_allclose(avg.calls, city / 34)
        self.assertTrue((avg.Station == AVERAGE).all())

    def test_summary_matches_the_counts(self):
        table = summary(self.history, PICKED)
        self.assertEqual(list(table.index), [*PICKED, AVERAGE])
        sfd10 = self.history[self.history.Station == "SFD 10"]
        week = sfd10[sfd10.ShiftDate >= "2026-10-15"].calls.mean()
        self.assertAlmostEqual(table.loc["SFD 10", "Last week"], round(week, 1))
        self.assertAlmostEqual(table.loc["SFD 10", "All history"], round(sfd10.calls.mean(), 1))
        self.assertIn(table.loc["SFD 10", "Busiest weekday"], ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])

    def test_category_shares_add_up_to_100(self):
        shares = category_shares(self.history, PICKED)
        self.assertEqual(list(shares.index), [*PICKED, AVERAGE])
        np.testing.assert_allclose(shares.sum(axis=1), 100)
        self.assertEqual(list(shares.columns), ["Fire", "Medical", "Non-emergency", "Other"])

    def test_weekday_means_run_monday_to_sunday(self):
        table = weekday_means(self.history, PICKED)
        self.assertEqual(list(table.index), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        sfd2 = self.history[self.history.Station == "SFD 2"]
        monday = sfd2[sfd2.ShiftDate.dt.dayofweek == 0].calls.mean()
        self.assertAlmostEqual(table.loc["Mon", "SFD 2"], monday)

    def test_trend_covers_the_last_90_known_shifts(self):
        table = trend(self.history, PICKED)
        self.assertEqual(len(table), 90)
        self.assertEqual(table.index.max(), pd.Timestamp("2026-10-21"))
        self.assertEqual(list(table.columns), [*PICKED, AVERAGE])
        # Later counts cannot change it.
        altered = self.counts.copy()
        altered.loc[altered.ShiftDate >= "2026-10-22", "calls"] = 999999
        pd.testing.assert_frame_equal(table, trend(known_history(altered, "2026-10-24"), PICKED))

    def test_citywide_is_the_sum_of_all_stations(self):
        city = citywide(self.history).set_index("ShiftDate")
        np.testing.assert_array_equal(city.calls, self.history.groupby("ShiftDate").calls.sum())
        self.assertTrue((city.Station == CITY).all())
        # One line only: no average station next to the city total.
        table = summary(citywide(self.history), [CITY], average=False)
        self.assertEqual(list(table.index), [CITY])
        self.assertAlmostEqual(table.loc[CITY, "All history"], round(city.calls.mean(), 1))
        shares = category_shares(citywide(self.history), [CITY], average=False)
        np.testing.assert_allclose(shares.sum(axis=1), 100)
        self.assertEqual(list(trend(citywide(self.history), [CITY], average=False).columns), [CITY])

    def test_monthly_is_the_mean_per_shift(self):
        city = citywide(self.history)
        months = monthly(city)
        oct26 = city[city.ShiftDate.dt.to_period("M") == "2026-10"].calls.mean()
        self.assertAlmostEqual(months[pd.Timestamp("2026-10-01")], oct26)

    def test_station_bar_chart_highlights_the_picked_stations(self):
        ids = sorted(self.history.Station.unique(), key=lambda s: int(s.split()[-1]))
        means = station_means(self.history, ids)
        self.assertEqual(list(means.index), ids)
        bars = station_bar_chart(means, ["SFD 10", "SFD 2"]).data[0]
        colors = dict(zip(bars.x, bars.marker.color))
        edges = dict(zip(bars.x, bars.marker.line.color))
        self.assertEqual((colors["SFD 10"], edges["SFD 10"]), (STATION_COLORS[0], STATION_EDGES[0]))
        self.assertEqual((colors["SFD 2"], edges["SFD 2"]), (STATION_COLORS[1], STATION_EDGES[1]))
        # Every other station, busy or quiet, is the same neutral grey, so only the picks stand out.
        rest = [s for s in ids if s not in ("SFD 10", "SFD 2")]
        self.assertEqual({colors[s] for s in rest}, {UNPICKED_BAR})
        self.assertEqual({edges[s] for s in rest}, {UNPICKED_EDGE})
        self.assertEqual(set(station_bar_chart(means).data[0].marker.color), {UNPICKED_BAR})

    def test_citywide_charts_use_the_rose_line_and_day_scale(self):
        # Pick colours mean a picked station; the whole city is a deep rose line over the
        # mint-to-rose fill, and its weekday bars are on that scale, the busiest rose.
        city = citywide(self.history)
        fig = trend_chart(trend(city, [CITY], average=False))
        line = next(t for t in fig.data if t.name == CITY)
        self.assertEqual((line.line.color, line.line.width), (ROSE_LINE, 3))
        self.assertEqual(next(t for t in fig.data if t.fill == "tozeroy").fillgradient.type, "vertical")
        means = weekday_means(city, [CITY], average=False)[CITY]
        bars = weekday_chart(means.to_frame()).data[0]
        self.assertEqual(bars.marker.color[list(means.index).index(means.idxmax())], DAY_STOPS[-1])
        # The quietest weekday is mint, so close averages still span the whole scale.
        self.assertEqual(bars.marker.color[list(means.index).index(means.idxmin())], DAY_STOPS[0])
        self.assertEqual(CITY_COLOR, ROSE_LINE)
        self.assertNotIn(CITY_COLOR, COLORS)

    def test_missing_shift_is_a_dashed_bridge_under_one_fill(self):
        # Oct 3 is missing: one fill runs Oct 1-5, a dashed line joins Oct 2 (12) and Oct 4 (11),
        # and the main line still has no value on Oct 3.
        days = pd.date_range("2026-10-01", periods=5)
        fig = history_line_chart(pd.Series([10, 12, np.nan, 11, 9.0], index=days))
        fills = [t for t in fig.data if t.fill == "tozeroy"]
        self.assertEqual([list(t.x) for t in fills], [list(days)])
        bridge = next(t for t in fig.data if t.line.dash == "dash")
        self.assertEqual(list(bridge.x[:2]), [days[1], days[3]])
        # The bridge is the rose line made half way to the panel; the fill is the day scale.
        self.assertEqual(bridge.line.color, mix(ROSE_LINE, PANEL_BG, 0.5))
        self.assertEqual(fills[0].fillgradient.colorscale[-1][1], "rgba(223, 159, 163, 0.8)")
        self.assertEqual(list(bridge.y[:2]), [12, 11])
        gap = next(t for t in fig.data if t.name == "No data")
        self.assertEqual(list(gap.x), [days[2]])
        self.assertEqual(gap.marker.opacity, 0)
        self.assertIn("No data for this shift (data feed gap)", gap.hovertemplate)
        self.assertTrue(np.isnan(fig.data[-1].y[2]))
        self.assertIsNone(fig.data[-1].fill)

    def test_monthly_means_per_station(self):
        # The long-term view the sidebar-station chart used to show, now per picked station.
        table = monthly_means(self.history, PICKED)
        self.assertEqual(list(table.columns), [*PICKED, AVERAGE])
        self.assertEqual(table.index.min(), pd.Timestamp("2022-01-01"))
        sfd10 = self.history[self.history.Station == "SFD 10"]
        old = sfd10.groupby(sfd10.ShiftDate.dt.to_period("M")).calls.mean()
        old.index = old.index.to_timestamp()
        pd.testing.assert_series_equal(table["SFD 10"].dropna(), old, check_names=False, check_freq=False)

    def test_category_counts_match_the_old_category_chart(self):
        # The old Explore chart showed part[GROUPS].mean(): average calls per shift per category.
        means = category_means(self.history, PICKED)
        sfd10 = self.history[self.history.Station == "SFD 10"]
        old = sfd10[["fire", "medical", "non_emergency", "other"]].mean()
        np.testing.assert_allclose(means.loc["SFD 10"].to_numpy(), old.to_numpy())
        # The hover text shows both the share and that number.
        bars = category_chart(category_shares(self.history, PICKED), means).data
        medical = next(b for b in bars if b.name == "Medical")
        self.assertIn("calls per shift", medical.hovertemplate)
        np.testing.assert_allclose(medical.customdata, means["Medical"].to_numpy())

    def test_station_shares_and_call_types(self):
        # Fire share: SoDo (SFD 14) is fire-heavy, the city is about 16%.
        shares, city = station_shares(self.history, "fire")
        totals = self.history.groupby("Station")[["fire", "calls"]].sum()
        self.assertAlmostEqual(shares["SFD 14"], 100 * totals.loc["SFD 14", "fire"] / totals.loc["SFD 14", "calls"])
        self.assertEqual(shares.idxmax(), "SFD 14")
        self.assertAlmostEqual(city, 100 * totals.fire.sum() / totals.calls.sum())
        # Choosing a call type makes every "calls" table count that type.
        fire_city = only_type(citywide(self.history), "fire")
        np.testing.assert_allclose(fire_city.calls, self.history.groupby("ShiftDate").fire.sum().to_numpy())
        self.assertEqual(set(CALL_TYPES), {"All calls", "Medical", "Fire", "Non-emergency", "Other"})

    def test_stacked_trend_adds_up_and_never_drops_to_zero(self):
        city = citywide(self.history)
        bands = type_trend(city)
        total = trend(city, [CITY], average=False)[CITY]
        np.testing.assert_allclose(bands.sum(axis=1, min_count=1), total, equal_nan=True)
        # Days without a 7-shift average are left out of the stacked chart, not drawn as 0.
        drawn = stacked_trend_chart(bands).data
        self.assertTrue(all(min(t.y) > 0 for t in drawn if t.stackgroup and t.name == "Medical"))
        self.assertFalse(any(np.isnan(np.asarray(t.y, dtype=float)).any() for t in drawn))

    def test_map_colours_match_the_chart_colours(self):
        self.assertEqual(station_color(PICKED, "SFD 2"), COLORS[1])
        # Lavender #BCA7ED, the 1st pick, as an RGBA list for the map.
        self.assertEqual(station_color(PICKED, "SFD 10", alpha=150), [188, 167, 237, 150])


class CitywideScreenTests(unittest.TestCase):
    def setUp(self):
        import os
        from unittest import mock

        patcher = mock.patch.dict(os.environ, {"CALLCAST_TODAY": "2026-10-24"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_citywide_tab_ignores_the_stations_picked_in_prediction(self):
        # Explore starts with the whole city; stations picked in the Prediction tab stay there.
        import os

        os.environ.setdefault("STREAMLIT_LOGGER_LEVEL", "error")
        os.environ.setdefault("CALLCAST_OFFLINE", "1")  # also in tests/__init__.py
        from streamlit.testing.v1 import AppTest

        from app_data import ROOT

        def citywide_table(app):
            city = next(t for t in app.tabs if t.label == "Citywide")
            return city.dataframe[0].value

        app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=60)
        self.assertFalse(app.exception, [e.message for e in app.exception])
        before = citywide_table(app)
        self.assertEqual(list(before.index), [CITY])
        app.multiselect[0].select("SFD 2").run(timeout=60)
        pd.testing.assert_frame_equal(before, citywide_table(app))
        # With nothing picked on the map, the Stations tab points to the map.
        stations = next(t for t in app.tabs if t.label == "Stations")
        hint = " ".join(plain(h.value) for h in stations.get("html"))
        self.assertIn("Click up to 3 station areas", hint)

    def test_citywide_follows_the_chosen_call_type(self):
        import os

        os.environ.setdefault("STREAMLIT_LOGGER_LEVEL", "error")
        os.environ.setdefault("CALLCAST_OFFLINE", "1")  # also in tests/__init__.py
        from streamlit.testing.v1 import AppTest

        from app_data import ROOT

        import json

        app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=60)

        def trend_traces():
            city = next(t for t in app.tabs if t.label == "Citywide")
            figure = json.loads(city.get("plotly_chart")[0].proto.spec)
            # Unnamed traces are only the light fills under a line.
            return [(t.get("name"), t.get("stackgroup")) for t in figure["data"] if t.get("name")]

        # All calls: one stacked band per call type plus the all-calls outline.
        self.assertEqual([n for n, g in trend_traces() if g], ["Medical", "Fire", "Other", "Non-emergency"])
        app.get("button_group")[0].set_value("Fire").run(timeout=60)
        # One call type: a single line again.
        self.assertEqual(trend_traces(), [(CITY, None)])
        self.assertFalse(app.exception, [e.message for e in app.exception])
        city = next(t for t in app.tabs if t.label == "Citywide")
        table = city.dataframe[0].value
        fire = known_history(load_tables()[1], "2026-10-24").groupby("ShiftDate").fire.sum()
        self.assertAlmostEqual(table.loc[CITY, "All history"], round(fire.mean(), 1))
        titles = " ".join(m.value for m in city.markdown)
        self.assertIn("Average fire calls per shift by station area", titles)
        caption = next(
            t for t in map(plain, (h.value for h in city.get("html"))) if t.startswith("Lighter")
        )
        self.assertIn("Most SFD 10 (6.5)", caption)  # the most fire calls per shift
        # The Stations map is shaded by fire share; SoDo (SFD 14) has the highest.
        stations = next(t for t in app.tabs if t.label == "Stations")
        share_note = next(
            t for t in map(plain, (h.value for h in stations.get("html")))
            if t.startswith("Rose")
        )
        self.assertIn("Highest SFD 14 (27%)", share_note)


class SelectionTests(unittest.TestCase):
    def test_clicked_areas_are_read_in_order_without_repeats(self):
        def area(name):
            return {"properties": {"Station": name}}

        event = {"selection": {"objects": {AREA_LAYER_ID: [area("SFD 5"), area("SFD 22"), area("SFD 5")],
                                           "station-dots": [{"station": "SFD 9"}]}}}
        self.assertEqual(selected_stations(event), ["SFD 5", "SFD 22"])
        self.assertEqual(area_selection(event), (AREA_LAYER_ID, ["SFD 5", "SFD 22"]))
        rotated = {"selection": {"objects": {f"{AREA_LAYER_ID}-3": [area("SFD 10")]}}}
        self.assertEqual(area_selection(rotated), (f"{AREA_LAYER_ID}-3", ["SFD 10"]))
        self.assertEqual(selected_stations(None), [])
        self.assertEqual(selected_stations({"selection": {"objects": {}}}), [])


if __name__ == "__main__":
    unittest.main()
