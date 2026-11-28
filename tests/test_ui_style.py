"""Checks of the header facts and the font configuration (no network)."""
from __future__ import annotations

import html
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import ui_style as ui  # noqa: E402

CM_FAMILY = "'Computer Modern Serif'"                                    # header (rotator) and theme font
CM_REPO = "https://cdn.jsdelivr.net/gh/dreampulse/computer-modern-web-font@"
CM_CSS = "/font/Serif/cmun-serif.css"


def test_fire_facts_have_title_and_text():
    assert [f["title"] for f in ui.FIRE_FACTS] == ["Where it started", "A blog boom", "Many flavours",
                                                   "Going mainstream", "Savings rate is the lever"]
    for fact in ui.FIRE_FACTS:
        assert set(fact) == {"title", "text"}
        assert isinstance(fact["title"], str) and fact["title"].strip()
        assert isinstance(fact["text"], str) and fact["text"].strip()


def test_rotator_contains_the_lead_and_every_fact():
    page = ui.rotator_html("<strong>FIRE</strong> intro")
    assert page.count('class="slide"') == page.count('class="dot"') == len(ui.FIRE_FACTS) + 1
    assert "<strong>FIRE</strong> intro" in page
    for fact in ui.FIRE_FACTS:
        assert html.escape(fact["title"]) in page and html.escape(fact["text"]) in page
    # the header is set in Computer Modern (its own stylesheet link), not in the body font FONT_STACK
    assert CM_FAMILY in page and CM_CSS in page and "__" not in page.replace("__init__", "")


def test_theme_font_matches_font_stack():
    """.streamlit/config.toml (theme font, used where the CSS does not reach, e.g. st.dataframe) loads
    Computer Modern from the same jsDelivr stylesheet as the header and the CSS, and the body font
    FONT_STACK / FONT_URL that the CSS loads are both defined."""
    with open(os.path.join(ROOT, ".streamlit", "config.toml"), encoding="utf8") as f:
        line = next(x for x in f if x.startswith("font = "))
    families = [x.strip() for x in line.split("=", 1)[1].strip().strip('"').split(",")]
    first, url = families[0].split(":", 1)
    assert first == CM_FAMILY.strip("'")
    assert url.startswith(CM_REPO) and url.endswith(CM_CSS)
    assert families[-1] == "serif"
    assert f"@import url('{ui.FONT_URL}')" in ui.CSS and f"font-family: {ui.FONT_STACK}" in ui.CSS
    assert CM_REPO in ui.CSS and CM_CSS in ui.CSS


def test_faq_has_nine_complete_entries():
    assert len(ui.FAQ) == 9
    for question, answer in ui.FAQ:
        assert question.strip().endswith("?") and answer.strip()


def test_hero_html_is_a_static_block_with_title_and_scroll_cue():
    markup = ui.hero_html()
    assert "data-fp-hero" in markup and 'class="fp-stage"' in markup
    assert ">FIRE Planner</div>" in markup and ">Scroll</span>" in markup and "fp-chevron" in markup
    assert "is-live" not in markup                      # the scroll-driven mode is switched on by hero_js only
    assert "<button" not in markup and "<script" not in markup


def test_hero_js_drives_the_parent_document_and_cleans_up():
    page = ui.hero_js()
    assert "<script>" in page and "__LERP__" not in page and "var LERP = 0.1" in page
    assert "window.parent" in page and '[data-testid="stMain"]' in page
    assert "prefers-reduced-motion" in page                # static block with reduced motion
    assert "passive: true" in page and "preventDefault" not in page   # never blocks native scrolling
    assert "removeEventListener" in page and "pagehide" in page and "__fpHero" in page


def test_splash_title_uses_the_system_font_stack_only():
    assert ui.SPLASH_FONT.startswith("-apple-system, BlinkMacSystemFont")
    assert ".fp-title {" in ui.CSS and "100vw" not in ui.CSS[ui.CSS.index("opening hero"):]
