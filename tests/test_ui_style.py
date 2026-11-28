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


def test_hero_html_is_the_two_line_headline_and_its_subtitle():
    markup = ui.hero_html()
    assert markup == ('<div class="fp-curtain"><div class="fp-headline">'
                      '<div role="heading" aria-level="1">'
                      "<span>Financial Independence.</span><span>Retire Early.</span></div>"
                      '<div class="fp-subtitle">Discover how to obtain it with our calculator</div>'
                      "</div></div>")
    assert "fp-chevron" in ui.hero_cue_html() and "<button" not in markup
    assert "FIRE Planner" not in markup and "fp-wordmark" not in ui.CSS     # no wordmark any more


def test_hero_panel_and_white_strip_fill_the_first_screen():
    assert ui.HERO_SVH == 90 and "min-height: 90svh;" in ui.HERO_CSS
    assert "height: 10svh;" in ui.HERO_CSS                                    # white strip with the cue
    assert ui._hero_at(0) == "contain calc(10svh + 0 * (100% - 10svh))"      # first frame
    assert "contain calc(10svh + 1 * (100% - 10svh))" in ui.HERO_CSS         # the lock
    stripe_end = ui._hero_stripe("0px", "4px")                                # the classic 4px hairline
    assert stripe_end in ui.HERO_CSS and ui.HERO_ACCENT_LINE == ui.SLATE_BLUE


def test_hero_collapse_is_pure_css_with_fallbacks():
    css = ui.HERO_CSS
    assert "@supports (animation-timeline: view())" in css and "view-timeline: --fp-collapse" in css
    assert "@media (prefers-reduced-motion: no-preference)" in css          # reduced motion: classic header
    assert ('[data-testid="stElementContainer"]:has(.fp-curtain),\n'
            '[data-testid="stElementContainer"]:has(.fp-cue) { display: none; }') in css   # default hidden
    assert "@supports not (animation-timeline: view())" in css and ".fp-js" in css    # JS fallback
    assert "100vw" not in css and "cubic-bezier(0.22, 1, 0.36, 1)" in css
    assert ui.HERO_CSS in ui.CSS


def test_hero_js_is_only_a_fallback_and_cleans_up():
    page = ui.hero_js()
    assert "<script>" in page and "__LERP__" not in page and "var LERP = 0.12" in page
    assert 'CSS.supports("animation-timeline: view()")' in page            # does nothing when CSS runs
    assert "window.parent" in page and '[data-testid="stMain"]' in page
    assert "passive: true" in page and "preventDefault" not in page        # never blocks native scrolling
    assert "removeEventListener" in page and "pagehide" in page and "__fpHero" in page


def test_splash_texts_and_header_title_use_the_system_font_stack():
    assert ui.SPLASH_FONT.startswith("-apple-system, BlinkMacSystemFont")
    for rule in (".fp-headline {", ".st-key-fp_hero .fp-hero-title {"):
        block = ui.CSS[ui.CSS.index(rule):]
        assert f"font-family: {ui.SPLASH_FONT}" in block[:block.index("}")]


def test_faq_and_disclaimer_contents():
    assert len(ui.FAQ) == 9 and len(ui.DISCLAIMER) == 12 and len(ui.DISCLAIMER_CONTACTS) == 4
    assert ui.DISCLAIMER_INTRO.startswith("Last updated: November 28, 2026.")
    for title, text in ui.DISCLAIMER:
        assert title.strip() and text.strip()
    assert [t for t, _ in ui.DISCLAIMER][0] == "Not financial advice" and ui.DISCLAIMER[-1][0] == "Acknowledgment"
    words = (ui.DISCLAIMER_INTRO + " ".join(t + " " + x for t, x in ui.DISCLAIMER)).lower()
    assert "optimistic" not in words and "course" not in words and "university" not in words


def test_header_buttons_are_not_part_of_the_hero():
    assert "FAQ" not in ui.hero_html() and "Disclaimer" not in ui.hero_html()


def test_one_body_style_on_the_text_screens():
    assert "fp-lead" not in ui.CSS                                             # no enlarged first paragraph
    assert "text-align: justify;" in ui.CSS and "text-align-last: left;" in ui.CSS and "hyphens: auto;" in ui.CSS
