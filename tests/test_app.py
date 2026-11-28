"""Smoke test of the Streamlit app (synthetic prices, no network)."""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import data  # noqa: E402
import market as mk  # noqa: E402
import optimizer as opt  # noqa: E402

UNIVERSE, WELCOME, WEALTH = 0, 1, 4                         # steps of app_fire.py (0 = intro screen)
PREFS, ASSUMPTIONS, SUMMARY, RESULTS = 5, 6, 7, 8
with open(os.path.join(ROOT, "app_fire.py"), encoding="utf8") as _f:   # app_fire runs the app on import
    N_SAMPLE_PATHS = int(re.search(r"^N_SAMPLE_PATHS = (\d+)", _f.read(), re.M).group(1))


def fake_prices(tickers, start=None):
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2008-01-01", "2024-12-31")
    mu = np.array([0.10, 0.08, 0.08, 0.09, 0.08, 0.03, 0.04, 0.03, 0.07]) / 252
    vol = np.array([0.15, 0.14, 0.16, 0.22, 0.20, 0.07, 0.08, 0.06, 0.17]) / np.sqrt(252)
    common = rng.normal(size=(len(days), 1))
    rets = mu + vol * (0.5 * common + np.sqrt(0.75) * rng.normal(size=(len(days), len(tickers))))
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=days, columns=list(tickers))


def offline(url):
    raise ConnectionError("no network")


@pytest.fixture
def app(monkeypatch):
    import streamlit as st
    st.cache_data.clear()
    monkeypatch.setattr(data, "download_prices", fake_prices)
    monkeypatch.setattr(mk, "_download", offline)            # local copies in data/
    monkeypatch.setitem(opt.CONFIG, "n_resamples", 5)
    return AppTest.from_file(os.path.join(ROOT, "app_fire.py"), default_timeout=120)


def charts(at):
    return " ".join(c.proto.spec for c in at.get("plotly_chart"))


def test_app_starts(app):
    app.run()
    assert not app.exception and not app.error


# ----------------------------------------------------------------------------- navigation
def button(at, text):
    return next(b for b in at.button if b.label == text)


LANDING_HEADINGS = ["What is this app?", "The investment universe", "Why these investments", "You stay in control"]


def test_landing_is_the_investment_universe_without_computation(app, monkeypatch):
    downloads = []
    monkeypatch.setattr(data, "download_prices", lambda *a, **k: downloads.append(a) or fake_prices(*a, **k))
    calls = count_resampling(monkeypatch)
    app.run()
    assert app.session_state["step"] == UNIVERSE and not app.exception
    assert [h.value for h in app.subheader] == LANDING_HEADINGS
    assert not app.table and bordered_blocks(app.main) == 0                   # article: no table, no card
    text = " ".join(m.value for m in app.markdown)
    assert ("Your plan invests in 9 exchange-traded funds (ETFs), one for each asset class: US equities (SPY), "
            "Swiss equities (SMICHA.SW), developed-market equities outside the US (EFA), emerging-market "
            "equities (EEM), US real estate (VNQ), US Treasury bonds with 7-10 year maturities (IEF), US "
            "investment-grade corporate bonds (LQD), US inflation-linked bonds (TIP) and gold (GLD).") in text
    assert "Gold (GLD) because it is uncorrelated with equities" in text and "no asset class can exceed 30%" in text
    assert "until age 95" in text
    assert not app.get("progress") and downloads == [] and calls == []       # no step count, no computation
    start = button(app, "Let's start")
    assert start.proto.type == "primary"
    start.click().run()
    assert app.session_state["step"] == WELCOME and not app.exception
    assert app.get("progress")[0].proto.text.startswith("Step 1 of 7")       # intro not counted
    button(app, "Back").click().run()
    assert app.session_state["step"] == UNIVERSE


def test_preset_reaches_summary_and_start_over_returns_to_the_universe(app):
    app.run()
    button(app, "Let's start").click().run()
    button(app, "Mid career (40)").click().run()
    assert app.session_state["step"] == SUMMARY and not app.exception
    assert app.get("progress")[0].proto.text.startswith("Step 7 of 7")
    rows = " ".join(m.value for m in app.markdown)
    assert "Amount to invest now" in rows
    button(app, "Show my plan").click().run()
    assert app.session_state["step"] == RESULTS and not app.exception
    button(app, "Change my answers").click().run()
    assert app.session_state["step"] == SUMMARY
    app.session_state["step"] = RESULTS
    app.run()
    button(app, "Start over").click().run()
    assert app.session_state["step"] == UNIVERSE and not app.exception
    assert [h.value for h in app.subheader] == LANDING_HEADINGS


# ----------------------------------------------------------------------------- FAQ and opening splash
import ui_style as ui  # noqa: E402


def hero_shown(at) -> bool:
    return any('<div class="fp-curtain">' in m.value for m in at.markdown)


def hero_script_shown(at) -> bool:
    return any("__fpHero" in c.proto.srcdoc for c in at.get("iframe"))


def snapshot(at) -> dict:
    return {k: at.session_state[k] for k in at.session_state.filtered_state if not str(k).startswith("_")}


ALL_STEPS = [UNIVERSE, WELCOME, WEALTH, PREFS, ASSUMPTIONS, SUMMARY, RESULTS]


def header_buttons(at) -> list:
    return [b.label for b in at.button if b.label in ("FAQ", "Disclaimer")]


@pytest.mark.parametrize("step", ALL_STEPS)
def test_faq_and_disclaimer_in_the_header_on_every_screen(app, step):
    app.session_state["step"] = step
    app.session_state["hero_seen"] = True
    app.run()
    assert not app.exception and header_buttons(app) == ["FAQ", "Disclaimer"]
    assert "fp_faq" not in [b.key for b in app.button]                         # no floating FAQ button
    assert ".st-key-fp_faq " not in ui.CSS and ".st-key-fp_faq{" not in ui.CSS


def snapshot_without_page(at) -> dict:
    return {k: v for k, v in snapshot(at).items() if k != "page"}


def bordered_blocks(node) -> int:
    """Number of st.container(border=True) blocks under node."""
    n = 0
    for child in getattr(node, "children", {}).values():
        proto = getattr(child, "proto", None)
        if proto is not None and hasattr(proto, "flex_container") and proto.flex_container.border:
            n += 1
        n += bordered_blocks(child)
    return n


def test_no_dialogs_left():
    with open(os.path.join(ROOT, "app_fire.py"), encoding="utf8") as f:
        assert "st.dialog" not in f.read()


@pytest.mark.parametrize("step", [WELCOME, ASSUMPTIONS, RESULTS])
def test_faq_page_replaces_the_screen_and_back_restores_it(app, monkeypatch, step):
    app.session_state["step"] = step
    app.session_state["swr"] = 3.5
    app.run()
    calls = count_resampling(monkeypatch)
    before, headings = snapshot(app), [h.value for h in app.subheader]
    button(app, "FAQ").click().run()
    assert not app.exception and app.session_state["page"] == "faq"
    assert [h.value for h in app.header] == ["Frequently asked questions"]
    assert [e.label for e in app.expander] == [q for q, _ in ui.FAQ]            # only the FAQ on the page
    assert not any(e.proto.expanded for e in app.expander) and not app.get("progress") and not app.tabs
    assert not hero_shown(app) and [b.label for b in app.button].count("\u2190 Back") == 2
    button(app, "Disclaimer").click().run()                                    # the other header button
    assert app.session_state["page"] == "disclaimer"
    button(app, "\u2190 Back").click().run()
    assert app.session_state["page"] is None and app.session_state["step"] == step
    assert snapshot(app) == before and [h.value for h in app.subheader] == headings
    assert calls == []                                                         # nothing recomputed
    if step == ASSUMPTIONS:
        assert app.slider(key="_swr").value == 3.5                             # the answer is still shown


def test_active_header_button_goes_back(app):
    app.session_state["step"] = WELCOME
    app.run()
    button(app, "Disclaimer").click().run()
    assert app.session_state["page"] == "disclaimer"
    button(app, "Disclaimer").click().run()
    assert app.session_state["page"] is None and app.session_state["step"] == WELCOME


def test_disclaimer_page_is_one_text_with_the_contact_block_last(app):
    app.session_state["step"] = WELCOME
    app.run()
    button(app, "Disclaimer").click().run()
    assert not app.expander and [h.value for h in app.header] == ["Disclaimer"]
    titles = [t for t, _ in ui.DISCLAIMER]
    assert [h.value for h in app.subheader] == titles + ["Contact"] and len(titles) == 12
    assert titles[-1] == "Acknowledgment" and "Contact" not in titles
    text = [m.value for m in app.markdown]
    assert f"**{ui.DISCLAIMER_INTRO}**" in text
    contact = next(m for m in text if m.startswith(ui.DISCLAIMER_CONTACT_LINE))
    assert contact.count("](mailto:") == 4 and "Luigi Dimonte - [luigi.dimonte@unil.ch](mailto:luigi.dimonte@unil.ch)" in contact
    assert text.index(contact) == len(text) - 1 or all("fp-" in m for m in text[text.index(contact) + 1:])
    assert "- we are not financial advisors or investment advisors" in " ".join(text)   # list as bullets


def test_hero_never_on_the_pages(app):
    app.run()
    assert hero_shown(app)
    button(app, "FAQ").click().run()
    assert not hero_shown(app) and not hero_script_shown(app)
    button(app, "\u2190 Back").click().run()
    assert app.session_state["step"] == UNIVERSE and hero_shown(app)            # not seen yet: back on landing


def test_results_note_opens_the_disclaimer_page(app, monkeypatch):
    app.session_state["step"] = RESULTS
    app.run()
    calls = count_resampling(monkeypatch)
    assert any(c.value == ui.RESULTS_NOTE for c in app.caption)
    button(app, "Read the disclaimer").click().run()
    assert not app.exception and app.session_state["page"] == "disclaimer" and not app.tabs
    button(app, "\u2190 Back").click().run()
    assert app.session_state["step"] == RESULTS and len(app.tabs) == 3 and calls == []


def test_hero_once_per_session_on_the_first_landing_only(app):
    app.run()
    assert hero_shown(app) and hero_script_shown(app) and not app.session_state["hero_seen"]
    button(app, "Let's start").click().run()
    assert app.session_state["step"] == WELCOME and app.session_state["hero_seen"]
    assert not hero_shown(app) and not hero_script_shown(app)
    button(app, "Back").click().run()                   # landing again, without the hero
    assert app.session_state["step"] == UNIVERSE and not hero_shown(app) and not hero_script_shown(app)
    for step in (WELCOME, WEALTH, SUMMARY, RESULTS):
        app.session_state["step"] = step
        app.run()
        assert not hero_shown(app)
    button(app, "Change my answers").click().run()
    assert app.session_state["step"] == SUMMARY and not hero_shown(app)
    app.session_state["step"] = RESULTS
    app.run()
    button(app, "Start over").click().run()             # not shown again in this session
    assert app.session_state["step"] == UNIVERSE and not hero_shown(app)


def test_hero_never_on_other_steps_even_if_not_seen(app):
    for step in (WELCOME, WEALTH, PREFS, ASSUMPTIONS, SUMMARY, RESULTS):
        app.session_state["step"] = step
        app.run()
        assert not app.session_state["hero_seen"] and not hero_shown(app) and not hero_script_shown(app)


def test_wealth_question_wording(app):
    app.session_state["step"] = WEALTH
    app.run()
    assert [n.label for n in app.number_input] == ["What is the sum you're willing to invest now (CHF)?"]


def test_results_show_probability_fan_chart_and_standard_error(app):
    app.session_state["step"] = RESULTS
    app.run()
    assert not app.exception and not app.error
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Chance of FIRE by 55"].endswith("%")
    captions = " ".join(c.value for c in app.caption)
    assert "Monte Carlo standard error" in captions and "10'000 simulated paths, seed 42" in captions
    assert "10th to 90th percentile" in charts(app) and "FIRE capital reached" in charts(app)
    lasts = metrics["Chance your money lasts until 95"]
    assert lasts.endswith("%") and 0 <= float(lasts.rstrip("%")) <= 100
    assert what_if_table(app).loc["Chance your money lasts until 95", "Current plan"] == lasts
    app.slider(key="wi_rate").set_value(60).run()                    # What if reacts
    assert not app.exception
    chance = what_if_table(app).loc["Chance by target age"]
    assert chance["Alternative"] != chance["Current plan"]
    lasts = what_if_table(app).loc["Chance your money lasts until 95"]
    assert float(lasts["Alternative"].rstrip("%")) > float(lasts["Current plan"].rstrip("%"))  # spends less


def traces(at):
    return [t for c in at.get("plotly_chart") for t in json.loads(c.proto.spec)["data"]]


def test_sample_paths_and_histogram(app):
    app.session_state["step"] = RESULTS
    app.run()
    names = [t.get("name") or "" for t in traces(app)]
    keys = [n for n in names if n.startswith("Sample paths that") and n.endswith(")")]
    assert len(keys) == 2
    assert sum(int(n.split("(")[1].rstrip(")")) for n in keys) == N_SAMPLE_PATHS   # every path is in one group
    chance = {m.label: m.value for m in app.metric}["Chance of FIRE by 55"]
    assert f"FIRE capital reached ({chance})" in names                         # same share as the probability
    spec = charts(app)
    assert "FIRE capital CHF" in spec and "target 55" in spec
    assert "today's money" not in spec


def test_fallback_warnings_are_shown(app):
    app.session_state["step"] = WELCOME          # the intro screen downloads nothing
    app.run()
    text = " ".join(w.value for w in app.warning)
    assert "using the local copy up to Jul 2025" in text and "DEXSZUS" in text


def set_hedging(at, value: bool):
    """Hedging is answered in the questionnaire (Assumptions step); then the plan is shown again."""
    at.session_state["step"] = ASSUMPTIONS
    at.run()
    at.toggle(key="_hedged").set_value(value).run()
    at.session_state["step"] = RESULTS
    at.run()
    assert not at.exception and not at.error


def test_hedging_is_a_questionnaire_answer_and_read_only_in_the_plan(app):
    app.session_state["step"] = RESULTS
    app.run()
    assert not app.get("toggle")                                     # read-only after submit
    assert any("fixed for this plan" in c.value for c in app.caption)

    def state():
        return allocation(app), {m.label: m.value for m in app.metric}
    x_h, metrics_h = state()
    set_hedging(app, False)
    x_u, metrics_u = state()
    assert not np.allclose(x_h.values, x_u.values)                   # new estimates, new portfolios
    assert metrics_h["Median wealth at 55"] != metrics_u["Median wealth at 55"]
    assert any(m.value == "no" for m in app.markdown)                # profile row: Currency hedging no
    set_hedging(app, True)
    assert state()[1] == metrics_h


def test_advanced_settings(app):
    app.session_state["step"] = ASSUMPTIONS
    app.run()
    assert not app.number_input                                      # no seed, number of paths is fixed
    rate = next(m for m in app.metric if m.label.startswith("Risk-free rate"))
    assert rate.label == "Risk-free rate for 15 years (real)"
    assert rate.value == f"{1.00545 / 1.01 - 1:.2%}"                 # 15J node of July 2025, inflation 1%
    app.checkbox(key="_rf_manual").set_value(True).run()
    app.number_input(key="_rf_flat").set_value(0.5).run()
    assert not app.exception
    assert any(m.label == "Risk-free rate used (real)" and m.value == "0.50%" for m in app.metric)


def test_every_questionnaire_step_renders(app):
    for step in range(RESULTS):
        app.session_state["step"] = step
        app.run()
        assert not app.exception


def test_widgets_are_restored_when_a_step_is_shown_again(app):
    """Regression: st.stop() after the questionnaire skipped Streamlit's clean-up of hidden widgets,
    so the browser showed default values (e.g. hedging off) instead of the stored answers."""
    app.session_state["step"] = ASSUMPTIONS
    app.run()
    app.slider(key="_swr").set_value(4.25).run()
    next(b for b in app.button if b.label == "Next").click().run()
    assert "_swr" not in app.session_state and "_hedged" not in app.session_state
    app.session_state["step"] = ASSUMPTIONS
    app.run()
    assert app.slider(key="_swr").value == 4.25 and app.toggle(key="_hedged").value is True


# ----------------------------------------------------------------------------- investment preferences
def what_if_table(at) -> pd.DataFrame:
    """The What if comparison (several st.table on the page: ui.show_table renders tables with it)."""
    return next(t.value for t in at.table if "Chance by target age" in t.value.index)


def allocation(at) -> pd.Series:
    df = next(t.value for t in at.table if "Weight" in t.value.columns and "Amount" in t.value.columns)
    return df["Weight"]                  # ui.show_table: st.table with the ETF column as row labels


def count_resampling(monkeypatch):
    calls = []
    real = opt.resample_weights
    monkeypatch.setattr(opt, "resample_weights", lambda *a, **k: calls.append(a[-1]) or real(*a, **k))
    return calls


def next_button(at):
    return next(b for b in at.button if b.label == "Next")


def test_no_preference_uses_default_rules(app):
    app.session_state["step"] = PREFS
    app.run()
    assert app.radio(key="_prefs").value == "No preference"
    assert any("At most 30% in any asset class, at most 15% in gold" in i.value for i in app.info)
    assert not next_button(app).disabled and not app.error
    app.session_state["step"] = RESULTS
    app.run()
    x = allocation(app)
    assert (x <= 0.30 + 1e-6).all() and x["GLD"] <= 0.15 + 1e-6 and abs(x.sum() - 1) < 1e-6
    text = " ".join(m.value for m in app.markdown)
    assert "Default rules" in text


def test_custom_table_excludes_and_forces_and_recomputes(app, monkeypatch):
    calls = count_resampling(monkeypatch)
    app.session_state["step"] = RESULTS
    app.run()
    default_x, n_default = allocation(app), len(calls)
    assert n_default == 1
    app.session_state["step"] = PREFS
    app.run()
    app.radio(key="_prefs").set_value("Yes").run()
    assert app.number_input(key="_hi_SPY").value == 30 and app.number_input(key="_hi_GLD").value == 15
    app.number_input(key="_hi_EEM").set_value(0.0).run()          # exclude
    app.number_input(key="_lo_IEF").set_value(20.0).run()         # forced minimum
    app.number_input(key="_hi_SPY").set_value(50.0).run()         # looser cap
    assert not app.error and len(calls) == n_default               # nothing computed while editing
    next_button(app).click().run()
    assert app.session_state["step"] == ASSUMPTIONS and len(calls) == n_default   # not before submit
    assert not app.exception and not app.error
    app.session_state["step"] = RESULTS
    app.run()
    assert len(calls) == n_default + 1                                          # new cache key
    assert not app.exception and not app.error
    x = allocation(app)
    assert x["EEM"] == 0.0 and x["IEF"] >= 0.20 - 1e-6 and abs(x.sum() - 1) < 1e-6
    assert not np.allclose(x.values, default_x.values)
    text = " ".join(m.value for m in app.markdown)
    assert "Your own rules" in text and "Emerging markets equities excluded" in text
    profile = " ".join(m.value for m in app.markdown if "own rules" in m.value)
    assert "Sovereign bonds (US Treasuries 7-10y) 20% - 30%" in profile
    # back to the defaults: the first cache entry is used again, nothing recomputed
    app.session_state["step"] = PREFS
    app.run()
    app.radio(key="_prefs").set_value("No preference").run()
    next_button(app).click().run()
    assert app.session_state["rules"] is None and len(calls) == n_default + 1


@pytest.mark.parametrize("key, value, msg", [
    ("_lo_SPY", 40.0, "US equities: the minimum weight (40%) is higher than the maximum (30%)"),
    ("_hi_GLD", 0.0, None),                                                      # still feasible
])
def test_infeasible_rules_block_the_run(app, monkeypatch, key, value, msg):
    calls = count_resampling(monkeypatch)
    app.session_state["step"] = PREFS
    app.run()
    app.radio(key="_prefs").set_value("Yes").run()
    app.number_input(key=key).set_value(value).run()
    errors = [e.value for e in app.error]
    if msg:
        assert any(msg in e for e in errors) and next_button(app).disabled
    else:
        assert not errors and not next_button(app).disabled
    assert calls == []                                                           # nothing before submit


def test_sum_of_maxima_below_100_is_blocked(app):
    app.session_state["step"] = PREFS
    app.run()
    app.radio(key="_prefs").set_value("Yes").run()
    for t in data.UNIVERSE:
        app.number_input(key=f"_hi_{t}").set_value(10.0).run()
    assert any("maximum weights add up to only 90%" in e.value for e in app.error)
    assert next_button(app).disabled


def test_infeasible_stored_rules_never_reach_the_optimiser(app, monkeypatch):
    calls = count_resampling(monkeypatch)
    n = len(data.UNIVERSE)
    app.session_state["rules"] = ((0.0,) * n, (0.1,) * n)
    app.session_state["step"] = RESULTS
    app.run()
    assert not app.exception and calls == []
    assert any("The investment rules cannot be met" in e.value for e in app.error)


# ----------------------------------------------------------------------------- expected returns
def results(at) -> dict:
    """Probability of FIRE and today's expected return (Portfolio tab caption)."""
    cap = next(c.value for c in at.caption if c.value.startswith("Expected return "))
    return {"P": float({m.label: m.value for m in at.metric}["Chance of FIRE by 55"].rstrip("%")),
            "m": float(cap.split()[2].rstrip("%")), "caption": cap}


def test_historical_estimates_are_declared(app):
    app.session_state["step"] = RESULTS
    app.run()
    assert "(real, historical estimate)" in results(app)["caption"]
    assert "an average of past returns (Feb 2008 - Dec 2024)" in results(app)["caption"]   # sample of fake_prices


def test_removed_inputs_and_methodology_expander(app):
    app.session_state["step"] = ASSUMPTIONS
    app.run()
    assert "_mu_adj" not in [s.key for s in app.slider] and "mu_adj" not in app.session_state
    assert "seed" not in app.session_state
    app.session_state["step"] = RESULTS
    app.run()
    assert "Model & methodology" not in [e.label for e in app.expander]
    assert "seed 42" in " ".join(c.value for c in app.caption)          # fixed seed fire.SEED


# ----------------------------------------------------------------------------- UI cleanup
def test_three_tabs_and_no_removed_charts(app):
    app.session_state["step"] = RESULTS
    app.run()
    assert [t.label for t in app.tabs] == ["Client profile", "Portfolio", "Probability of FIRE"]
    subheaders = [h.value for h in app.subheader]
    assert "How the portfolio changes over time" in subheaders
    assert any(h.startswith("Rebalancing after the first year") for h in subheaders)
    assert "What if" in subheaders
    for gone in ("Where your portfolio sits among all possible portfolios",
                 "Chance of being financially independent"):
        assert gone not in subheaders
    names = {t.get("name") for t in traces(app)}
    assert not names & {"Volatility (real, %)", "Constrained efficient frontier", "Your plan"}
    assert {"Current plan", "Alternative"} <= names                      # What if chart stays


def test_what_if_reset_restores_the_questionnaire_answers(app):
    app.session_state["step"] = RESULTS
    app.run()
    rate, age = app.slider(key="wi_rate").value, app.slider(key="wi_age").value
    assert (rate, age) == (43, 55)                                       # 65'000 / 150'000, target 55
    app.slider(key="wi_rate").set_value(70).run()
    app.slider(key="wi_age").set_value(60).run()
    changed = what_if_table(app).loc["Chance by target age", "Alternative"]
    next(b for b in app.button if b.label == "Reset to initial answers").click().run()
    assert not app.exception
    assert (app.slider(key="wi_rate").value, app.slider(key="wi_age").value) == (rate, age)
    chance = what_if_table(app).loc["Chance by target age"]
    assert chance["Alternative"] == chance["Current plan"] != changed


# ----------------------------------------------------------------------------- compute once at submit
def test_resampling_runs_once_at_submit_and_never_for_other_answers(app, monkeypatch):
    calls = count_resampling(monkeypatch)
    for step in range(RESULTS):                                          # the whole questionnaire
        app.session_state["step"] = step
        app.run()
        assert not app.exception
    assert calls == []
    next(b for b in app.button if b.label == "Show my plan").click().run()
    assert app.session_state["step"] == RESULTS and len(calls) == 1 and not app.exception
    p0 = what_if_table(app).loc["Chance by target age", "Current plan"]
    for key, value in (("wi_rate", 60), ("wi_age", 58)):                 # What if
        app.slider(key=key).set_value(value).run()
    next(b for b in app.button if b.label == "Reset to initial answers").click().run()
    assert len(calls) == 1
    # answers that do not enter the resampling: age, income, expenses, wealth, FIRE age, SWR,
    # inflation, risk range
    for key, value in (("age", 35), ("income", 160_000), ("expenses", 70_000), ("wealth", 500_000),
                       ("target_age", 52), ("swr", 3.5), ("infl", 2.0), ("risk_manual", True)):
        app.session_state[key] = value
        if "_" + key in app.session_state:                               # widget shows the new answer
            del app.session_state["_" + key]
        app.run()
        assert not app.exception and not app.error
    assert len(calls) == 1
    assert what_if_table(app).loc["Chance by target age", "Current plan"] != p0   # the plan did change
    set_hedging(app, False)                                              # inputs of the resampling
    assert len(calls) == 2


def test_manual_risk_range(app, monkeypatch):
    calls = count_resampling(monkeypatch)
    app.session_state["step"] = ASSUMPTIONS
    app.run()
    assert not app.get("slider") or "_sig_min" not in [w.key for w in app.slider]   # default: no sliders
    app.checkbox(key="_risk_manual").set_value(True).run()
    lo, hi = app.slider(key="_sig_min").min, app.slider(key="_sig_max").max
    assert lo < hi and calls == []                                       # point range: no resampling
    app.slider(key="_sig_min").set_value(round(lo + 1.0, 2)).run()
    app.slider(key="_sig_max").set_value(round(lo + 2.0, 2)).run()
    app.slider(key="_sig_min").set_value(round(lo + 3.0, 2)).run()       # lowest above highest
    assert any("cannot be higher" in e.value for e in app.error)
    assert next(b for b in app.button if b.label == "Next").disabled
    app.slider(key="_sig_min").set_value(round(lo + 1.0, 2)).run()
    app.session_state["step"] = RESULTS
    app.run()
    assert not app.exception and len(calls) == 1
    row = next(m.value for m in app.markdown if "set manually" in m.value)
    assert f"minimum risk setting {lo + 1.0:.2f}%" in row and f"maximum risk setting {lo + 2.0:.2f}%" in row


# ----------------------------------------------------------------------------- no wealth yet
def test_zero_wealth_shows_the_target_mix_without_amounts(app):
    app.session_state["step"] = RESULTS
    app.session_state["wealth"] = 0
    app.run()
    assert not app.exception and not app.error
    table = next(t.value for t in app.table if "Weight" in t.value.columns and "Asset class" in t.value.columns
                 and "New target weight" not in t.value.columns)
    assert "Amount" not in table.columns
    weights = table["Weight"].astype(float)
    assert weights.notna().all() and weights.sum() == pytest.approx(1.0)
    assert "Target mix" in charts(app) and "Amount to invest now" not in charts(app)
    captions = " ".join(c.value for c in app.caption)
    assert "You start with CHF 0. These weights apply to your first savings" in captions
    assert "Expected return" in captions
    trades = next(t.value for t in app.table if "New target weight" in t.value.columns)
    assert (trades["Trade"] == "Buy").all() and trades["Amount"].sum() > 0     # first savings invested


def test_zero_wealth_and_zero_savings_is_stopped_with_a_message(app):
    app.session_state["step"] = RESULTS
    app.session_state["wealth"] = 0
    app.session_state["income"] = app.session_state["expenses"] = 60_000
    app.run()
    assert not app.exception
    assert any("nothing to invest" in e.value for e in app.error)


# ----------------------------------------------------------------------------- currency hedging cards
@pytest.mark.parametrize("hedged,wealth", [(True, 100_000), (False, 100_000), (True, 0)])
def test_hedging_cards_follow_the_weights_of_today(app, hedged, wealth):
    app.session_state["step"] = RESULTS
    app.session_state["hedged"] = hedged
    app.session_state["wealth"] = wealth
    app.run()
    assert not app.exception and not app.error
    w = next(t.value for t in app.table if "Weight" in t.value.columns and "Asset class" in t.value.columns
             and "New target weight" not in t.value.columns)["Weight"].astype(float)
    usd = f"{w.drop('SMICHA.SW').sum():.0%}"
    m = {x.label: x for x in app.metric}
    with_hedge, without_hedge, cost = (m["Share of portfolio exposed to currency risk (hedged)"],
                                       m["Share of portfolio exposed to currency risk (unhedged)"],
                                       m["Estimated yearly hedging cost"])
    assert with_hedge.value == "0%" and not with_hedge.proto.delta          # same for either choice
    assert without_hedge.value == usd
    assert without_hedge.proto.delta.startswith("CHF") == (wealth > 0)       # amount exposed without hedge
    assert cost.help.startswith("Hedging protects you from a falling US dollar.")
    if hedged:
        assert cost.value.endswith("%") and cost.value != "0%"
    else:
        assert cost.value == "0%"
    assert "Forward hedge (notional)" not in m
    assert any("Only the dollar/franc risk is hedged" in c.value and "(EFA)" in c.value and "(EEM)" in c.value
               for c in app.caption)
