"""Presentation layer for app_fire.py: CSS, colour palette, Plotly template and table helpers.
Nothing in here computes anything; it only decides how results look.
"""
from __future__ import annotations
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import html
import json

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
import streamlit.components.v1 as components
# ----------------------------------------------------------------------------- palette (single source)

NAVY = "#111111" # editorial black: primary text and controls
BLUE = "#7897C5" # restrained institutional blue accent
STEEL = "#6A7078" # muted steel grey
MIST = "#F4F4F6" # pale card surface
LINE = "#DADCE0" # soft borders and gridlines
GREY = "#73777D" # secondary captions and labels
GOLD = "#A88A4B" # muted gold accent (chart colorway)
RED = "#111111" # retained API constant; monochrome visual treatment
FAN_OUTER = "rgba(17, 17, 17, 0.07)"
FAN_INNER = "rgba(17, 17, 17, 0.16)"
REACHED = "#245A49" # forest green for paths reaching FIRE
MISSED = "#A24735" # muted red for paths missing FIRE
# header band: change the burgundy here, in one place
ACCENT_BURGUNDY = "#7A1F2B" # header background; white text on it: 10.2:1 contrast (WCAG AA)
HERO_TEXT = "#FFFFFF" # title and "+" box on the burgundy band
HERO_LEAD = "#F3E6E8"
HERO_ACCENT_LINE = "#8BBCE0" # clear alpine sky blue accent # muted alpine/slate blue hairline separating header from page
SLATE_BLUE = "#8BBCE0" # clear alpine sky blue for progress bar and interactive controls
SWISS_RED = "#D52B1E" # official Swiss flag red # intro paragraph: 8.4:1 on the burgundy
TABLE_ROW = "#FAFBFC" # table body rows (as before, with st.dataframe)
TABLE_GRID = "#E2E4E7" # lines between table cells
TABLE_BORDER = "#E2E4E7" # outer table border
TABLE_RADIUS = "0.5rem" # rounded table corners; they also clip the burgundy header row
BUTTON_RADIUS = "999px" # corner radius of every button: "999px" = pill, e.g. "10px" for softer corners
CARD_RADIUS = "16px"    # corner radius of metric cards, bordered containers, alerts, expanders and inputs
# one hue per asset

ASSET_COLORS: Dict[str, str] = {
    "SPY": "#1D3557",        # US equities: deep institutional navy
    "SMICHA.SW": "#B82534",  # Swiss equities: Swiss crimson red
    "EFA": "#5468A8",        # Developed markets ex-US: muted indigo
    "EEM": "#2A7B88",        # Emerging markets: muted teal
    "VNQ": "#C46D4E",        # US real estate: refined terracotta
    "IEF": "#2D6A4F",        # Sovereign bonds: forest green
    "LQD": "#6FA8DC",        # Corporate bonds: alpine blue
    "TIP": "#7A6382",        # Inflation-linked bonds: muted plum
    "GLD": "#D9A726",        # Gold: luminous refined gold
}
OUTLINE = dict(color="#FFFFFF", width=1)
# Computer Modern (LaTeX look) for the whole app, in one place. Web font: Computer Modern Unicode
# Serif (SIL Open Font License) from jsDelivr, pinned to a commit of dreampulse/computer-modern-web-font.
# Only regular, bold, italic and bold italic exist: weights up to 500 render as 400, 600+ as bold.
# .streamlit/config.toml repeats this stack for st.dataframe, which draws on a canvas (CSS cannot reach
# it); tests/test_ui_style.py checks that the two stay the same.
FONT_URL = ("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700"
            "&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;0,8..60,700;1,8..60,400&display=swap")
FONT_STACK = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_SERIF = "'Source Serif 4', Georgia, 'Times New Roman', serif"
# splash title only: Apple's San Francisco through the system stack (never bundled or downloaded)
SPLASH_FONT = '-apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro", "Helvetica Neue", Inter, Arial, sans-serif'
# ----------------------------------------------------------------------------- Plotly template

pio.templates["fire"] = go.layout.Template(layout=go.Layout(
    font=dict(family=FONT_STACK, size=14, color=NAVY),
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#FFFFFF",
    colorway=[BLUE, STEEL, NAVY, "#9CA5B0", GOLD, MIST],
    xaxis=dict(automargin=True, showgrid=False, zeroline=False, showline=True, linecolor=LINE, linewidth=1,
            ticks="outside", tickcolor=LINE, ticklen=4,
            title=dict(font=dict(family=FONT_STACK, size=12, color=GREY))),
    yaxis=dict(automargin=True, showgrid=True, gridcolor="#ECEDEF", gridwidth=1, zeroline=False, showline=False,
            title=dict(font=dict(family=FONT_STACK, size=12, color=GREY))),
    legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0,
            font=dict(family=FONT_STACK, size=12, color=NAVY), bgcolor="rgba(0,0,0,0)"),
    hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=LINE, font=dict(family=FONT_STACK, size=12, color=NAVY)),
    margin=dict(l=10, r=10, t=30, b=10),
    hovermode="closest",
    separators=".'",
))
pio.templates.default = "fire"

def show(fig: go.Figure, **kwargs) -> None:
    """Render a figure with our own template (Streamlit's theme would override the palette)."""
    st.plotly_chart(fig, theme=None, config={"displaylogo": False}, **kwargs)

# ----------------------------------------------------------------------------- tables

WRAP_COLUMNS = ("Asset class",)         # long text columns: the only cells that may wrap (between words)


def show_table(df: pd.DataFrame, formats: Optional[Dict[str, Callable]] = None,
                hide_index: bool = True, align: Optional[str] = None,
                wrap: Sequence[str] = WRAP_COLUMNS) -> None:
    """Static table (st.table, HTML), so that it gets the table style of the CSS below like every
    other table: burgundy header row, black text (st.dataframe draws on a canvas CSS cannot style).
    Cells are aligned by type (text left, numbers right) unless `align` ("left"/"right") is given,
    e.g. for numbers already formatted as text. No cell or header breaks inside a value (CSS
    nowrap; the table scrolls sideways on narrow screens) except the text columns in `wrap`."""
    formats = dict(formats or {})
    if hide_index:                       # st.table ignores Styler.hide: show the first column as the
        first = df.columns[0]            # row labels instead (header kept, no 0..n column)
        df = df.set_index(first)
        first_format = formats.pop(first, None)
    sty = df.style.format(formats, na_rep="-")
    if hide_index and first_format is not None:
        sty = sty.format_index(first_format, axis="index")
    if align:
        sty = sty.set_properties(**{"text-align": f"{align} !important"})   # beats Streamlit's inline style
    wrap_cols = [c for c in wrap if c in df.columns]
    if wrap_cols:
        sty = sty.set_properties(subset=wrap_cols, **{"white-space": "normal !important",
                                                      "min-width": "5.5rem"})
    st.table(sty)

# ----------------------------------------------------------------------------- CSS

# ----------------------------------------------------------------------------- opening hero (CSS)
# On the first landing screen the classic burgundy header (fp_hero) starts HERO_SVH svh tall with its
# content (fp_head: title row + rotating facts) at the bottom, under the headline of hero_html; the
# white page shows below its slanted edge. Scrolling brings fp_head up natively until it sits where the
# classic header sits: from there the page is the classic first screen. fp_head is the subject of a view
# timeline (--fp-collapse); its "contain" range ends exactly at the lock (fp_head at the top) and starts
# (100 - HERO_SVH)svh before the first frame, so every range below is offset by that much: progress 0 is
# the first frame, 1 the lock, and no height needs to be measured. The headline fades out and rises, the
# slanted edge flattens, the light-blue stripe along it thins into the classic 4px hairline, the header
# content fades in and Streamlit's fixed top bar reappears at the lock. Without scroll-driven animations
# hero_js does the same from scroll events; with reduced motion, or if neither runs, the classic header
# is shown and the hero is hidden.
HERO_SVH = 90                 # burgundy panel on the first frame (svh); the white strip with the scroll cue
                              # fills the rest of the first screen, so the landing content starts below it
HERO_SLANT = "7vh"            # rise of the slanted bottom edge, from left to right
HERO_STRIPE = "8px"           # light-blue stripe along the slanted edge (thins to the 4px hairline)
_HERO_OFFSET = f"{100 - HERO_SVH}svh"


def _hero_at(p: float) -> str:
    """Position in the view timeline at collapse progress p (0 = first frame, 1 = lock)."""
    return f"contain calc({_HERO_OFFSET} + {p} * (100% - {_HERO_OFFSET}))"


def _hero_layout(scope: str) -> str:
    return """
__S__ [data-testid="stMain"] { overflow-x: hidden; }
__S__ .st-key-fp_hero {
min-height: __H__vh;
min-height: __H__svh;
justify-content: flex-end;
padding-top: 0;
padding-bottom: 0;
overflow: clip;
box-shadow: none;
}
__S__ .st-key-fp_hero::after { top: 0; height: auto; }
__S__ [data-testid="stElementContainer"]:has(.fp-cue) {
display: block;
height: __STRIP__svh;
margin-top: calc(-1.6rem - 1rem);       /* starts right under the panel (its margin and the gap) */
}
__S__ .fp-cue { height: __STRIP__svh; }
__S__ [data-testid="stElementContainer"]:has(.fp-curtain) {
display: block;
position: absolute;
inset: 0;
z-index: 1;
margin: 0;
pointer-events: none;
animation: none;
}
""".replace("__S__", scope).replace("__H__", str(HERO_SVH)).replace("__STRIP__", str(100 - HERO_SVH))


_HERO_EASE = "cubic-bezier(0.22, 1, 0.36, 1)"


def _hero_timeline(selector: str, keyframes: str, start: float, end: float, ease: str = _HERO_EASE) -> str:
    return (f"{selector} {{ animation: {keyframes} linear both; animation-timing-function: {ease}; "
            f"animation-timeline: --fp-collapse; animation-range: {_hero_at(start)} {_hero_at(end)}; }}\n")


def _hero_clip(slant: str) -> str:
    return f"polygon(0 0, 100% 0, 100% calc(100% - {slant}), 0 100%)"


def _hero_stripe(slant: str, width: str) -> str:
    """The band of the given width just above the slanted edge (inside the burgundy panel)."""
    return (f"polygon(0 calc(100% - {width}), 100% calc(100% - {slant} - {width}), "
            f"100% calc(100% - {slant}), 0 100%)")


_CSS_SCOPE = ".stApp:has(.fp-curtain)"
_JS_SCOPE = ".stApp:has(.fp-curtain.fp-js)"
HERO_CSS = ("""
/* ---------------------------------------------------------------- opening hero (see _hero_layout) */
[data-testid="stElementContainer"]:has(.fp-curtain),
[data-testid="stElementContainer"]:has(.fp-cue) { display: none; }
.fp-curtain { position: absolute; inset: 0; }
.fp-headline {
position: absolute;
left: 5.5vw;
right: 5.5vw;
top: 11vh;
top: 11svh;
margin: 0;
font-family: __FONT__ !important;
font-size: clamp(2.5rem, 5.5vw, 5.5rem);   /* longest line about 58% of the width on desktop */
font-weight: 700;
line-height: 1.04;
letter-spacing: -0.02em;
color: __WHITE__;
overflow-wrap: break-word;
}
.fp-headline span { display: block; }
.fp-subtitle {
margin-top: 1.2rem;
font-family: __FONT__ !important;
font-size: clamp(1.05rem, 1.7vw, 1.6rem);
font-weight: 400;
line-height: 1.35;
letter-spacing: 0;
color: rgba(255, 255, 255, 0.85);
}
/* scroll cue in the white strip under the diagonal (outside the clipped panel) */
.fp-cue { height: 100%; display: flex; align-items: center; justify-content: center; }
.fp-chevron { width: 1.6rem; height: 1.6rem; animation: fpBounce 2.4s ease-in-out infinite; }
.fp-chevron svg { display: block; width: 100%; height: 100%; }
@keyframes fpBounce { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(6px); } }
@keyframes fpHeroOut { from { opacity: 1; } to { opacity: 0; } }
@keyframes fpHeroIn { from { opacity: 0; } to { opacity: 1; } }
@keyframes fpHeadIn { from { opacity: 0; visibility: hidden; } to { opacity: 1; visibility: visible; } }
@keyframes fpHeadlineOut { from { opacity: 1; transform: none; } to { opacity: 0; transform: translate3d(0, -6vh, 0); } }
@keyframes fpSlant { from { clip-path: __CLIP0__; } to { clip-path: __CLIP1__; } }
@keyframes fpStripe { from { clip-path: __STRIPE0__; } to { clip-path: __STRIPE1__; } }
@keyframes fpRevealUp { from { opacity: 0; transform: translate3d(0, 24px, 0); } to { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: no-preference) {
@supports (animation-timeline: view()) {
""".replace("__CLIP0__", _hero_clip(HERO_SLANT)).replace("__CLIP1__", _hero_clip("0px"))
    .replace("__STRIPE0__", _hero_stripe(HERO_SLANT, HERO_STRIPE)).replace("__STRIPE1__", _hero_stripe("0px", "4px"))
    + _hero_layout(_CSS_SCOPE)
    + f"{_CSS_SCOPE} {{ timeline-scope: --fp-collapse; }}\n"
    + f"{_CSS_SCOPE} .st-key-fp_head {{ view-timeline: --fp-collapse block; }}\n"
    + _hero_timeline(f"{_CSS_SCOPE} .st-key-fp_head", "fpHeadIn", 0.35, 0.95)
    + _hero_timeline(f"{_CSS_SCOPE} .fp-headline", "fpHeadlineOut", 0, 0.55)
    + _hero_timeline(f"{_CSS_SCOPE} .fp-cue", "fpHeroOut", 0, 0.08, "linear")
    + _hero_timeline(f"{_CSS_SCOPE} .st-key-fp_hero", "fpSlant", 0, 1)
    + _hero_timeline(f"{_CSS_SCOPE} .st-key-fp_hero::after", "fpStripe", 0, 1)
    + _hero_timeline(f'{_CSS_SCOPE} header[data-testid="stHeader"]', "fpHeroIn", 0.96, 0.98, "linear")
    + f"""/* the ETF rows and the other landing elements fade up as they scroll into view */
{_CSS_SCOPE} .st-key-fp_quiz tbody tr,
{_CSS_SCOPE} .st-key-fp_quiz [data-testid="stElementContainer"]:not(:has(table)) {{
animation: fpRevealUp linear both; animation-timing-function: {_HERO_EASE};
animation-timeline: view(); animation-range: entry 5% entry 80%;
}}
}}
@supports not (animation-timeline: view()) {{
""" + _hero_layout(_JS_SCOPE)
    + f"""{_JS_SCOPE} .st-key-fp_hero {{ clip-path: {_hero_clip("var(--fp-s, 0vh)")}; }}
{_JS_SCOPE} .st-key-fp_hero::after {{ animation: none; clip-path: {_hero_stripe("var(--fp-s, 0vh)", "var(--fp-t, 4px)")}; }}
"""
    + """}
}
""").replace("__FONT__", SPLASH_FONT).replace("__WHITE__", HERO_TEXT)


CSS = f"""
<style>
@import url('https://cdn.jsdelivr.net/gh/dreampulse/computer-modern-web-font@master/font/Serif/cmun-serif.css');
@import url('{FONT_URL}');
:root {{
--ink: {NAVY};
--accent: {BLUE};
--slate: {STEEL};
--surface: {MIST};
--line: {LINE};
--muted: {GREY};
--radius: 0px;
--ease: cubic-bezier(0.22, 1, 0.36, 1);
--shadow-hover: 0 12px 30px rgba(17, 17, 17, 0.075);
}}
@keyframes fpFadeUp {{
from {{ opacity: 0; transform: translateY(12px); }}
to {{ opacity: 1; transform: translateY(0); }}
}}
@keyframes fpLineIn {{
from {{ transform: scaleX(0); }}
to {{ transform: scaleX(1); }}
}}
html, body, [class*="st-"], .stMarkdown, .stText, button, input, textarea, select, label {{
font-family: {FONT_STACK};
-webkit-font-smoothing: antialiased;
}}
[data-testid="stIconMaterial"] {{ font-family: "Material Symbols Rounded" !important; }}
.stApp, [data-testid="stAppViewContainer"] {{ background: #FFFFFF; color: var(--ink); overflow-x: hidden; }}
/* Streamlit chrome */
header[data-testid="stHeader"] {{ background: {ACCENT_BURGUNDY} !important; }}
header[data-testid="stHeader"] button,
header[data-testid="stHeader"] a,
header[data-testid="stHeader"] span,
header[data-testid="stHeader"] svg {{ color: {HERO_TEXT} !important; fill: {HERO_TEXT} !important; }}
header[data-testid="stHeader"] button:hover {{ background: rgba(255,255,255,0.12) !important; }}
/* End users get no Deploy button, main menu (Settings, theme chooser) or toolbar; the header band stays
   (fixed height, so nothing shifts). config.toml also sets client.toolbarMode = "minimal". */
[data-testid="stMainMenu"], [data-testid="stAppDeployButton"], [data-testid="stToolbar"] {{ display: none !important; }}
/* Layout: wide, editorial, with generous white space */
[data-testid="stMainBlockContainer"], .block-container {{
max-width: 1080px;
padding: 0 2.5rem 5rem 2.5rem;
}}
@media (max-width: 720px) {{
[data-testid="stMainBlockContainer"], .block-container {{ padding: 0 1rem 3rem 1rem; }}
}}
/* Hero: keep the existing content, change only its presentation */
.st-key-fp_hero {{
background: {ACCENT_BURGUNDY};
width: 100vw;
position: relative;
left: calc(50% + var(--fp-shift, 0px));
right: 50%;
margin-left: -50vw;
margin-right: -50vw;
--fp-side: max(2.5rem, calc((100vw - 1080px) / 2 + 2.5rem));   /* side padding of the header band */
padding: 0 var(--fp-side);
gap: 0 !important;
margin-top: -1rem;
margin-bottom: 1.6rem;
overflow: hidden;
box-shadow: 0 -4rem 0 0 {ACCENT_BURGUNDY};
}}
.st-key-fp_hero::after {{
content: "";
position: absolute;
left: 0;
right: 0;
bottom: 0;
height: 4px;
background: {HERO_ACCENT_LINE};
transform-origin: left center;
animation: fpLineIn 700ms var(--ease) both;
}}
.st-key-fp_hero > div {{ animation: fpFadeUp 520ms var(--ease) both; }}
.st-key-fp_hero {{ width: 100vw !important; max-width: 100vw !important; box-sizing: border-box; }}
.st-key-fp_hero iframe {{ display: block; }}
/* the rotating-text iframe sizes itself to its tallest slide: let its wrapper follow */
.st-key-fp_hero [data-testid="stElementContainer"]:has(iframe) {{ height: auto !important; flex: 0 0 auto !important; }}
@media (max-width: 720px) {{
.st-key-fp_hero {{ --fp-side: 1rem; padding: 0 1rem; }}
}}
.fp-hero-title-row {{
display: flex;
flex-wrap: wrap;
align-items: center;
justify-content: center;
text-align: center;
gap: 0.9rem;
margin-bottom: 1.15rem;
}}
.fp-hero-swiss-cross {{
display: inline-flex;
align-items: center;
justify-content: center;
flex-shrink: 0;
width: clamp(32px, 3.2vw, 44px);
height: clamp(32px, 3.2vw, 44px);
border: 1.5px solid {HERO_TEXT};
box-sizing: border-box;
line-height: 0;
}}
.fp-hero-swiss-cross svg {{
width: 100%;
height: 100%;
display: block;
}}
.st-key-fp_hero .fp-hero-title {{
font-family: {SPLASH_FONT} !important;
font-size: clamp(2.7rem, 4.6vw, 4.3rem) !important;
font-weight: 600 !important;
color: {HERO_TEXT} !important;
margin: 0 !important;
letter-spacing: -0.02em;
overflow-wrap: anywhere;
line-height: 1.02;
}}
/* header content (title row + rotating facts + FAQ / Disclaimer): one block holding the vertical padding
   of the band, so the hero can align it and the buttons centre on it. The side padding keeps the
   centred title and facts clear of the buttons on the right (mirrored on the left to stay centred). */
.st-key-fp_head {{
gap: 0 !important;
position: relative;
padding: 3.6rem max(0px, calc(14.5rem - var(--fp-side))) 1.4rem;
}}
.st-key-fp_actions {{
position: absolute !important;
top: 50%;
right: calc(1.5rem - var(--fp-side));
transform: translateY(-50%);
width: auto !important;
z-index: 2;
gap: 0.5rem !important;
flex-wrap: nowrap !important;
}}
.st-key-fp_actions button[data-testid^="stBaseButton"] {{
background: transparent !important;
border: 1.5px solid {HERO_TEXT} !important;
border-radius: {BUTTON_RADIUS} !important;
min-height: 2.3rem;
padding: 0 1.1rem !important;
white-space: nowrap;
box-shadow: none;
}}
.st-key-fp_actions button[data-testid^="stBaseButton"] p {{
color: {HERO_TEXT} !important;
font-family: {FONT_STACK} !important;
font-size: 0.92rem !important;
font-weight: 500 !important;
white-space: nowrap !important;
}}
.st-key-fp_actions button[data-testid^="stBaseButton"]:hover {{ background: {HERO_TEXT} !important; }}
.st-key-fp_actions button[data-testid^="stBaseButton"]:hover p {{ color: {ACCENT_BURGUNDY} !important; }}
@media (max-width: 720px) {{
.st-key-fp_head {{ padding: 3.2rem 0 1.2rem; }}
/* narrow screens: the buttons move under the facts, centred and smaller */
.st-key-fp_actions {{
position: static !important;
transform: none;
justify-content: center !important;
margin-top: 0.6rem;
}}
.st-key-fp_actions button[data-testid^="stBaseButton"] {{ min-height: 2rem; padding: 0 0.9rem !important; }}
.st-key-fp_actions button[data-testid^="stBaseButton"] p {{ font-size: 0.82rem !important; }}
}}
/* results: educational note with a text button that opens the disclaimer */
.st-key-fp_note {{ gap: 0.5rem !important; align-items: baseline !important; justify-content: flex-start !important; }}
.st-key-fp_note > div {{ flex: 0 0 auto !important; width: auto !important; }}
.st-key-fp_note [data-testid="stCaptionContainer"] p {{ margin: 0 !important; line-height: 1.5 !important; }}
.st-key-fp_note button[data-testid="stBaseButton-tertiary"] {{ min-height: 0 !important; padding: 0 !important; }}
.st-key-fp_note button[data-testid="stBaseButton-tertiary"] p {{
font-size: 0.9rem !important; line-height: 1.5 !important; margin: 0 !important; color: {ACCENT_BURGUNDY} !important; text-decoration: underline;
text-underline-offset: 2px;
}}
.st-key-fp_quiz {{
width: 100%;
max-width: 820px;
margin: 0 auto;
}}
/* Typography */
h1, h2, h3, h1 *, h2 *, h3 * {{ color: var(--ink) !important; }}
h1, h2 {{ font-family: {FONT_SERIF} !important; }}
h2 {{
font-size: 2rem !important;
font-weight: 600 !important;
letter-spacing: -0.02em;
line-height: 1.2 !important;
}}
h3 {{
font-family: {FONT_SERIF} !important;
font-size: 1.45rem !important;
font-weight: 600 !important;
letter-spacing: -0.01em;
padding-top: 0.2rem !important;
}}
p, li {{ font-size: 1.02rem; line-height: 1.6; color: #1F1F1F; }}
[data-testid="stCaptionContainer"], .stCaption {{ color: #52565C !important; font-size: 0.9rem; }}
[data-testid="stCaptionContainer"] p {{ font-size: 0.9rem !important; color: #52565C !important; }}
.fp-eyebrow {{
display: inline-block;
font-size: 0.8rem;
font-weight: 600;
letter-spacing: 0.1em;
text-transform: uppercase;
color: var(--muted);
margin-bottom: 0.45rem;
}}
/* Main content appears softly, without changing the DOM/content */
[data-testid="stMainBlockContainer"] > div > div > div:not(.st-key-fp_hero) {{
animation: fpFadeUp 480ms 80ms var(--ease) both;
}}
/* Cards / bordered Streamlit containers: pale grey, flat, institutional */
[data-testid="stVerticalBlockBorderWrapper"] {{
border: 0 !important;
border-radius: {CARD_RADIUS} !important;
background: #F4F4F6;
box-shadow: none;
padding: 0.35rem;
transition: transform 220ms var(--ease), box-shadow 260ms var(--ease), background-color 220ms ease;
}}
[data-testid="stVerticalBlockBorderWrapper"]:hover {{
transform: translateY(-2px);
box-shadow: var(--shadow-hover);
background: #F2F2F4;
}}
/* Streamlit 1.50 draws st.container(border=True) on the stVerticalBlock itself (no wrapper, no testid of
   its own), so the radius goes on every vertical block; it only shows where a block has a border. The
   full-width burgundy hero keeps its square edges. */
[data-testid="stVerticalBlock"]:not(.st-key-fp_hero) {{ border-radius: {CARD_RADIUS}; }}
[data-testid="stForm"] {{ border-radius: {CARD_RADIUS}; }}
/* charts: the light chart background is drawn inside Plotly's SVG, so the container clips it */
[data-testid="stPlotlyChart"] {{ border-radius: {CARD_RADIUS}; overflow: hidden; }}
/* number inputs: the border sits on the container around the field and the -/+ buttons */
[data-testid="stNumberInputContainer"] {{ border-radius: {CARD_RADIUS} !important; overflow: hidden; }}
[data-testid="stNumberInputContainer"] [data-baseweb="input"] {{ border-radius: 0 !important; }}
/* a row of metric cards: every card as tall as the tallest (e.g. the one with a delta line) */
[data-testid="stColumn"]:has(> [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] > [data-testid="stMetric"]) > [data-testid="stVerticalBlock"],
[data-testid="stElementContainer"]:has(> [data-testid="stMetric"]) {{ height: 100%; }}
[data-testid="stMetric"] {{ height: 100%; box-sizing: border-box; }}
/* Metric cards stay quieter and more analytical */
[data-testid="stMetric"] {{
position: relative;
overflow: hidden;
background: #FFFFFF;
border: 1px solid var(--line);
border-radius: {CARD_RADIUS};
padding: 0.9rem 0.95rem;
box-shadow: none;
transition: transform 180ms var(--ease), box-shadow 220ms var(--ease), border-color 180ms ease;
}}
[data-testid="stMetric"]::before {{
content: "";
position: absolute;
top: 0;
left: 0;
width: 100%;
height: 3px;
background: {SLATE_BLUE} !important;
transform: scaleX(0);
transform-origin: left;
transition: transform 240ms var(--ease);
}}
[data-testid="stMetric"]:hover {{
transform: translateY(-2px);
box-shadow: 0 9px 22px rgba(17,17,17,0.065);
border-color: {SLATE_BLUE};
}}
[data-testid="stMetric"]:hover::before {{ transform: scaleX(1); }}
/* metric labels wrap between words instead of being cut off with "..." (five cards in a row) */
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {{
white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
}}
/* currency-hedging cards: long labels wrap between words into balanced lines and take the same
   height in every card, so the values line up; values and the second line stay on one line, no delta arrow */
.st-key-fp_fx [data-testid="stMetricLabel"] {{ min-height: 2.6em; align-items: flex-start; }}
.st-key-fp_fx [data-testid="stMetricLabel"] p {{ text-wrap: balance; }}
.st-key-fp_fx [data-testid="stMetricValue"], .st-key-fp_fx [data-testid="stMetricDelta"] {{
white-space: nowrap !important;
}}
.st-key-fp_fx [data-testid="stMetricDelta"] svg {{ display: none; }}
.st-key-fp_fx [data-testid="stCaptionContainer"] {{ margin-top: 0.4rem; }}
[data-testid="stMetricLabel"] p {{
font-size: 0.9rem !important;
font-weight: 500;
letter-spacing: 0.01em;
color: var(--muted) !important;
}}
[data-testid="stMetricValue"] {{
color: var(--ink) !important;
font-family: {FONT_SERIF} !important;
font-weight: 600;
font-size: clamp(1.2rem, 1.5vw, 1.48rem) !important;
font-variant-numeric: lining-nums tabular-nums;
}}
/* Progress */
[data-testid="stProgress"] [data-testid="stMarkdownContainer"] p {{
font-size: 0.96rem !important;
color: var(--ink) !important;
}}
[data-testid="stProgress"] [role="progressbar"]:has(> div:empty),
[data-testid="stProgress"] [role="progressbar"] div:has(> div:empty) {{
background: #ECEEF2 !important;
border-radius: 0 !important;
}}
[data-testid="stProgress"] [role="progressbar"] div:empty {{
background: {SLATE_BLUE} !important;
border-radius: 0 !important;
transition: width 500ms var(--ease);
}}
/* Buttons: restrained black/white system with subtle motion */
.stButton > button, [data-testid^="stBaseButton"] {{
border-radius: 0 !important;
min-height: 2.75rem;
padding-left: 1.1rem !important;
padding-right: 1.1rem !important;
font-weight: 500;
font-size: 1.08rem;
letter-spacing: 0;
transition: transform 150ms var(--ease), box-shadow 200ms var(--ease), background-color 180ms ease,
color 180ms ease, border-color 180ms ease;
}}
.stButton > button p, [data-testid^="stBaseButton"] p {{
font-size: 0.98rem !important;
}}
.stButton > button:hover, [data-testid^="stBaseButton"]:hover {{
transform: translateY(-1px);
}}
[data-testid="stBaseButton-primary"] {{
background: #FFFFFF !important;
border: 1.5px solid {ACCENT_BURGUNDY} !important;
color: var(--ink) !important;
font-weight: 600 !important;
}}
[data-testid="stBaseButton-primary"] p,
[data-testid="stBaseButton-primary"] div,
[data-testid="stBaseButton-primary"] span {{
color: var(--ink) !important;
font-weight: 600 !important;
}}
[data-testid="stBaseButton-primary"]:hover {{
background: rgba(122, 31, 43, 0.06) !important;
border-color: {ACCENT_BURGUNDY} !important;
box-shadow: 0 6px 16px rgba(122, 31, 43, 0.08);
}}
[data-testid="stBaseButton-secondary"] {{
background: transparent !important;
border: 1px solid #CFCFD2 !important;
color: var(--ink) !important;
}}
/* Rounded buttons: only the corner radius changes (BUTTON_RADIUS). button[...] has the specificity of
   ".stButton > button" above and comes later, so it wins; toolbar and chart/table icons stay square. */
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-secondary"],
button[data-testid="stBaseButton-tertiary"],
[data-testid="stFormSubmitButton"] button,
[data-testid="stDownloadButton"] button,
button[data-testid^="stBaseButton-pills"],
button[data-testid^="stBaseButton-segmented_control"] {{ border-radius: {BUTTON_RADIUS} !important; }}
/* "Change my answers" / "Start over": never wrap the label; on wider screens the two buttons take
   the width of their text and the row wraps instead (phones keep Streamlit's stacked full-width buttons) */
.st-key-fp_change button p, .st-key-fp_restart button p {{ white-space: nowrap; }}
@media (min-width: 641px) {{
[data-testid="stHorizontalBlock"]:has(.st-key-fp_change) {{ flex-wrap: wrap; row-gap: 0.5rem; }}
[data-testid="stColumn"]:has(.st-key-fp_change), [data-testid="stColumn"]:has(.st-key-fp_restart) {{
flex: 0 0 auto !important; width: auto !important; min-width: 0 !important;
}}
[data-testid="stHorizontalBlock"]:has(.st-key-fp_change) > [data-testid="stColumn"]:first-child {{
flex: 1 1 12rem !important; width: auto !important; min-width: 0 !important;
}}
}}
[data-testid="stBaseButton-secondary"]:hover {{
border-color: {SLATE_BLUE} !important;
background: #FFFFFF !important;
box-shadow: 0 6px 16px rgba(17,17,17,0.055);
}}
/* Inputs */
[data-testid="stWidgetLabel"] p {{
font-size: 0.98rem !important;
color: var(--ink) !important;
}}
[data-baseweb="input"], [data-baseweb="select"] > div {{
border-radius: {CARD_RADIUS} !important;
background: #FFFFFF !important;
}}
[data-baseweb="input"] input, [data-baseweb="select"] {{
font-size: 0.98rem !important;
}}
[data-baseweb="input"]:focus-within,
[data-baseweb="select"] > div:focus-within {{
box-shadow: 0 0 0 1.5px {SLATE_BLUE} !important;
}}
input, textarea {{ caret-color: var(--accent); }}
/* Sliders / radio / checkbox accents */
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {{
background: {SLATE_BLUE} !important;
border: 2px solid #FFFFFF !important;
box-shadow: 0 0 0 1px {SLATE_BLUE} !important;
transition: transform 120ms ease;
}}
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"]:hover {{ transform: scale(1.08); }}
.stSlider [data-baseweb="slider"] > div > div > div {{ background: {SLATE_BLUE} !important; }}
/* Tabs */
[data-testid="stTabs"] [role="tablist"] {{
border-bottom: 1px solid var(--line);
gap: 1.6rem;
}}
[data-testid="stTabs"] [role="tab"] p {{
font-size: 1rem;
font-weight: 500;
color: var(--muted);
transition: color 160ms ease;
}}
[data-testid="stTabs"] [role="tab"]:hover p {{ color: var(--ink); }}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p {{ color: var(--ink); font-weight: 600; }}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
background-color: {ACCENT_BURGUNDY} !important;
height: 2px;
}}
/* Dividers */
hr, [data-testid="stDivider"] {{ border-color: var(--line) !important; }}
/* Tables */
/* every table (ui.show_table and st.table): burgundy header row, black body text, light rows */
[data-testid="stTable"] {{
border: 1px solid {TABLE_BORDER};
border-radius: {TABLE_RADIUS};
overflow: hidden;
background: {TABLE_ROW};
}}
/* narrow screens: the table scrolls sideways (Streamlit's inner wrapper div) instead of squeezing columns */
[data-testid="stTable"] > div {{ overflow-x: auto !important; overflow-y: hidden; -webkit-overflow-scrolling: touch; }}
[data-testid="stTable"] table {{ border-collapse: separate; border-spacing: 0; width: 100%; border: none !important; }}
[data-testid="stTable"] th, [data-testid="stTable"] td {{
background: {TABLE_ROW} !important;
color: #000000 !important;
border: none !important;
border-right: 1px solid {TABLE_GRID} !important;
border-bottom: 1px solid {TABLE_GRID} !important;
padding: 0.7rem 0.85rem;
font-size: 0.95rem;
white-space: nowrap;                 /* never break inside a value, ticker or header word */
overflow-wrap: normal;
word-break: keep-all;
hyphens: none;
}}
[data-testid="stTable"] tr > :last-child {{ border-right: none !important; }}
[data-testid="stTable"] tbody tr:last-child > * {{ border-bottom: none !important; }}
[data-testid="stTable"] p {{ color: inherit !important; font-size: inherit !important; }}
[data-testid="stTable"] thead th {{
background: {ACCENT_BURGUNDY} !important;
color: {HERO_TEXT} !important;
text-align: left !important;
border-right-color: rgba(255,255,255,0.18) !important;
border-bottom: none !important;
}}
[data-testid="stTable"] td {{
font-family: {FONT_STACK};
font-size: 1.08rem;
font-variant-numeric: lining-nums tabular-nums;
}}
[data-testid="stTable"] th {{ font-weight: 500; }}
[data-testid="stTable"] tbody th {{ text-align: left !important; }}
[data-testid="stTable"] tbody tr > * {{ transition: background-color 140ms ease; }}
[data-testid="stTable"] tbody tr:hover > * {{ background: #F2F3F5 !important; }}
@media (max-width: 640px) {{
[data-testid="stTable"] th, [data-testid="stTable"] td {{ padding: 0.45rem 0.4rem; }}
[data-testid="stTable"] td {{ font-size: 0.88rem; }}
[data-testid="stTable"] th {{ font-size: 0.82rem; }}
}}
[data-testid="stDataFrame"] {{
border: 1px solid var(--line);
border-radius: 0;
overflow: hidden;
background: #FFFFFF;
}}
/* Expanders */
[data-testid="stExpander"] details {{
border: 1px solid var(--line) !important;
border-radius: {CARD_RADIUS} !important;
background: #FFFFFF;
transition: border-color 160ms ease, box-shadow 200ms ease;
}}
[data-testid="stExpander"] details:hover {{
border-color: #BFC2C7 !important;
box-shadow: 0 6px 16px rgba(17,17,17,0.04);
}}
[data-testid="stExpander"] summary p {{ font-size: 1rem; font-weight: 500; color: var(--ink); }}
/* Alerts */
[data-testid="stAlert"], [data-testid="stAlertContainer"] {{ border-radius: {CARD_RADIUS} !important; }}
/* Article screens (Investment universe, FAQ, Disclaimer): one centred reading column on the white page,
   no card; serif headings, body text in a comfortable size and line height, burgundy bullets */
.st-key-fp_article, .st-key-fp_page {{
width: 100%;
margin: 0 auto;
padding: 2.25rem 0 3.5rem;                /* + the header margin and gap: about 4.5-5rem under the header */
box-sizing: border-box;
}}
.st-key-fp_article {{ max-width: 720px; }}
.st-key-fp_page {{ max-width: 820px; }}
.st-key-fp_article h3, .st-key-fp_page h3 {{
font-size: 1.7rem !important;
line-height: 1.25 !important;
margin: 1.5rem 0 -0.25rem !important;     /* + the 1rem element gap: about 2.5rem above, 0.75rem below */
padding: 0 !important;
}}
.st-key-fp_article > div:first-child h3 {{ margin-top: 0 !important; }}
.st-key-fp_page h2 {{ font-size: 2.3rem !important; margin: 1.25rem 0 0.25rem !important; padding: 0 !important; }}
/* one body style for every paragraph and bullet (st.markdown / st.write blocks only: not button or
   expander labels), justified with hyphenation; the <html> element is lang="en" */
.st-key-fp_article [data-testid="stMarkdown"] :is(p, li),
.st-key-fp_page [data-testid="stMarkdown"] :is(p, li) {{
font-size: 1.1rem !important;
font-weight: 400;
line-height: 1.75 !important;
letter-spacing: normal;
color: #3A3D42 !important;
text-align: justify;
text-justify: inter-word;
text-align-last: left;                    /* the last line (and lines before a <br>) is not stretched */
-webkit-hyphens: auto;
hyphens: auto;
overflow-wrap: break-word;
}}
/* same spacing in every block: the text starts right under its heading, paragraphs and lists 1rem apart */
.st-key-fp_article [data-testid="stMarkdownContainer"] :is(p, ul, ol),
.st-key-fp_page [data-testid="stMarkdownContainer"] :is(p, ul, ol) {{ margin: 0 0 1rem 0 !important; }}
.st-key-fp_article [data-testid="stMarkdownContainer"] > :last-child,
.st-key-fp_page [data-testid="stMarkdownContainer"] > :last-child {{ margin-bottom: 0 !important; }}
.st-key-fp_article li, .st-key-fp_page li {{ margin: 0 0 0.5rem 0 !important; }}
.st-key-fp_article li:last-child, .st-key-fp_page li:last-child {{ margin-bottom: 0 !important; }}
.st-key-fp_article li::marker, .st-key-fp_page li::marker {{ color: {ACCENT_BURGUNDY}; }}
@media (max-width: 600px) {{
.st-key-fp_article [data-testid="stMarkdown"] :is(p, li),
.st-key-fp_page [data-testid="stMarkdown"] :is(p, li) {{ text-align: left; }}
}}
.st-key-fp_page strong {{ color: #23262B; }}
.st-key-fp_page summary p {{ font-size: 1.05rem !important; line-height: 1.5 !important; color: var(--ink) !important; }}
.st-key-fp_start_row {{ margin-top: 2.5rem; }}
.st-key-fp_start_row button {{ min-width: 13rem; }}

/* Accessibility */
@media (prefers-reduced-motion: reduce) {{
*, ::before, ::after {{
animation-duration: 0.001ms !important;
animation-iteration-count: 1 !important;
transition-duration: 0.001ms !important;
scroll-behavior: auto !important;
}}
}}
""" + HERO_CSS + """</style>
"""

def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)

# ----------------------------------------------------------------------------- header with rotating facts

# Slides 2..N of the header (slide 1 is the intro paragraph). Edit the texts here, in one place.
FIRE_FACTS = [
    {"title": "Where it started",
     "text": "The ideas behind FIRE go back to the 1992 book “Your Money or Your Life” by Vicki Robin and "
             "Joe Dominguez. Dominguez had left a Wall Street career in his early thirties."},
    {"title": "A blog boom",
     "text": "Jacob Lund Fisker’s “Early Retirement Extreme” (2010) and the Mr. Money Mustache blog "
             "(started in 2011) helped turn the idea into an online movement."},
    {"title": "Many flavours",
     "text": "Lean FIRE (frugal), Fat FIRE (comfortable spending), Barista FIRE (part-time work covers part "
             "of the costs) and Coast FIRE (save early, then let it grow until the traditional retirement age)."},
    {"title": "Going mainstream",
     "text": "The movement reached a wide audience around 2018. In a late-2020 survey of US adults by Shopify "
             "and the Angus Reid Group, 9% of non-retired adults said they were actively pursuing FIRE and "
             "39% were considering it."},
    {"title": "Savings rate is the lever",
     "text": "FIRE followers often aim to save 50–70% of their income. Spending less both raises what you "
             "save and lowers the capital you need."},
]
ROTATE_SECONDS = 20

# Client-side carousel in its own iframe (st.components.v1.html), so it keeps rotating while Python
# computes. The slides are stacked in one grid cell: the widget is as tall as its longest slide at the
# current width and never changes height between slides; the (same-origin) iframe sets its own height.
_ROTATOR = """<!doctype html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/dreampulse/computer-modern-web-font@master/font/Serif/cmun-serif.css">
<style>
html, body { margin: 0; padding: 0; background: transparent; overflow: hidden; }
body { font-family: 'Computer Modern Serif', Georgia, serif; color: __LEAD__; -webkit-font-smoothing: antialiased; }
.rot { max-width: 60rem; margin: 0 auto; text-align: center; }
.slides { display: grid; }
.slide { grid-area: 1 / 1; margin: 0; font-size: 1.05rem; line-height: 1.62; opacity: 0; visibility: hidden;
         transition: opacity 400ms ease, visibility 0s linear 400ms; }
.slide.on { opacity: 1; visibility: visible; transition: opacity 400ms ease, visibility 0s; }
.slide strong, .title { color: __TEXT__; font-weight: 700; }
.slide em { font-style: italic; }
.title { display: block; margin-bottom: 0.4rem; font-size: 0.78rem; font-weight: 600; letter-spacing: 0.12em; text-transform: uppercase; opacity: 0.88; }
.nav { display: flex; flex-wrap: wrap; align-items: center; justify-content: center; gap: 0.1rem; margin-top: 0.75rem; }
button { font: inherit; color: __TEXT__; background: none; border: 0; padding: 0; margin: 0; cursor: pointer;
         opacity: 0.7; transition: opacity 150ms ease; }
button:hover, button:focus-visible, .dot.on { opacity: 1; }
button:focus-visible { outline: 1px solid __TEXT__; outline-offset: 2px; }
.arrow { width: 2rem; height: 2rem; font-size: 1.5rem; line-height: 1; }
.dot { width: 1.3rem; height: 2rem; display: inline-flex; align-items: center; justify-content: center; }
.dot::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: __TEXT__; opacity: 0.55; }
.dot.on::before { opacity: 1; transform: scale(1.25); }
@media (prefers-reduced-motion: reduce) { .slide, .slide.on { transition: none; } }
</style></head><body>
<div class="rot" id="rot" role="region" aria-roledescription="carousel" aria-label="About FIRE">
  <div class="slides">__SLIDES__</div>
  <div class="nav">
    <button class="arrow" id="prev" type="button" aria-label="Previous">&lsaquo;</button>__DOTS__
    <button class="arrow" id="next" type="button" aria-label="Next">&rsaquo;</button>
  </div>
</div>
<script>
(function () {
  var slides = document.querySelectorAll(".slide"), dots = document.querySelectorAll(".dot");
  var n = slides.length, DELAY = __DELAY__, TICK = 250, K_IDX = "fp_header_slide", K_LAST = "fp_header_last";
  function load(k) { try { return sessionStorage.getItem(k); } catch (e) { return null; } }
  function save(k, v) { try { sessionStorage.setItem(k, String(v)); } catch (e) {} }
  var i = parseInt(load(K_IDX), 10), last = parseInt(load(K_LAST), 10), now = Date.now();
  if (!(i >= 0 && i < n)) i = 0;
  if (!(last <= now && now - last < 2 * DELAY)) last = now;
  var hoverUntil = 0;
  function restart() { last = Date.now(); save(K_LAST, last); }
  function show(k) {
    i = (k + n) % n;
    for (var j = 0; j < n; j++) {
      slides[j].classList.toggle("on", j === i); slides[j].setAttribute("aria-hidden", j === i ? "false" : "true");
      dots[j].classList.toggle("on", j === i); dots[j].setAttribute("aria-current", j === i ? "true" : "false");
    }
    save(K_IDX, i);
  }
  function go(k) { show(k); restart(); }
  function tick() {
    var t = Date.now();
    if (t >= hoverUntil && t - last >= DELAY) go(i + 1);
    setTimeout(tick, TICK);
  }
  function hovering(e) { if (e.pointerType === "mouse") hoverUntil = Date.now() + DELAY; }
  function leave() { if (hoverUntil) { hoverUntil = 0; restart(); } }
  document.getElementById("prev").onclick = function () { go(i - 1); };
  document.getElementById("next").onclick = function () { go(i + 1); };
  for (var j = 0; j < n; j++) (function (k) { dots[k].onclick = function () { go(k); }; })(j);
  var rot = document.getElementById("rot");
  rot.addEventListener("pointerenter", hovering);
  rot.addEventListener("pointermove", hovering);
  rot.addEventListener("pointerleave", function (e) { if (e.pointerType === "mouse") leave(); });
  document.documentElement.addEventListener("mouseleave", leave);
  window.addEventListener("blur", leave);
  document.addEventListener("visibilitychange", function () { if (document.hidden) leave(); });
  function fit() {
    try {
      var f = window.frameElement, h = Math.ceil(rot.getBoundingClientRect().height) + 2;
      if (f && Math.abs(f.getBoundingClientRect().height - h) > 1) f.style.height = h + "px";
    } catch (e) {}
  }
  if (window.ResizeObserver) new ResizeObserver(fit).observe(rot);
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(fit);
  window.addEventListener("resize", fit);
  show(i); save(K_LAST, last); fit();
  setTimeout(tick, TICK);
})();
</script></body></html>"""


def rotator_html(lead: str) -> str:
    """Header carousel: slide 1 = lead (HTML written in app_fire.py), then FIRE_FACTS (escaped)."""
    slides = [lead] + [f'<span class="title">{html.escape(f["title"])}</span>{html.escape(f["text"])}'
                       for f in FIRE_FACTS]
    body = "".join(f'<p class="slide" role="group" aria-label="{k + 1} of {len(slides)}">{s}</p>'
                   for k, s in enumerate(slides))
    dots = "".join(f'<button class="dot" type="button" aria-label="Show {k + 1} of {len(slides)}"></button>'
                   for k in range(len(slides)))
    out = _ROTATOR
    for key, val in (("__FONT_URL__", FONT_URL), ("__FONT__", FONT_STACK), ("__LEAD__", HERO_LEAD),
                     ("__TEXT__", HERO_TEXT), ("__DELAY__", json.dumps(ROTATE_SECONDS * 1000)),
                     ("__SLIDES__", body), ("__DOTS__", dots)):
        out = out.replace(key, val)
    return out


# ----------------------------------------------------------------------------- opening hero and FAQ
HERO_HEADLINE = ("Financial Independence.", "Retire Early.")
HERO_SUBTITLE = "Discover how to obtain it with our calculator"
_CHEVRON = (f'<svg viewBox="0 0 24 24" fill="none" stroke="{ACCENT_BURGUNDY}" stroke-width="1.6" '
            f'stroke-linecap="round" stroke-linejoin="round"><polyline points="5 9 12 16 19 9"/></svg>')


def hero_html(headline: Tuple[str, str] = HERO_HEADLINE, subtitle: str = HERO_SUBTITLE) -> str:
    """Opening hero, placed inside the burgundy header (header(hero=True)): the headline (one line per
    span) and its subtitle, which fade out together; styled by HERO_CSS."""
    lines = "".join(f"<span>{html.escape(line)}</span>" for line in headline)
    return (f'<div class="fp-curtain"><div class="fp-headline">'
            f'<div role="heading" aria-level="1">{lines}</div>'
            f'<div class="fp-subtitle">{html.escape(subtitle)}</div>'
            f'</div></div>')


def hero_cue_html() -> str:
    """Scroll cue for the white strip under the hero (placed right after the header)."""
    return f'<div class="fp-cue" aria-hidden="true"><div class="fp-chevron">{_CHEVRON}</div></div>'


# Fallback for browsers without scroll-driven animations: runs in a height-0 component iframe (same
# origin) and drives the same collapse in the PARENT document from scroll events (progress p of fp_head
# from its first position, at the bottom of the burgundy panel, to the top, with a light inertia). Does nothing when the CSS version
# runs or with reduced motion. One instance at a time (window.__fpHero), cleaned up when the iframe goes
# away or the hero leaves the page. Never blocks native scrolling.
_HERO_JS = """<!doctype html><html><head><meta charset="utf-8"></head><body><script>
(function () {
  var P = window.parent, D;
  try { D = P.document; } catch (e) { return; }
  if (P.__fpHero) { try { P.__fpHero.destroy(); } catch (e) {} }
  var curtain = D.querySelector(".fp-curtain");
  if (!curtain) return;
  if (P.CSS && P.CSS.supports && P.CSS.supports("animation-timeline: view()")) return;      // pure CSS
  if (!P.matchMedia || !P.matchMedia("(prefers-reduced-motion: no-preference)").matches) return;
  var hero = D.querySelector(".st-key-fp_hero"), head = D.querySelector(".st-key-fp_head"),
      bar = D.querySelector('header[data-testid="stHeader"]');
  if (!hero || !head) return;
  var headline = curtain.querySelector(".fp-headline"), cue = D.querySelector(".fp-cue");
  var LERP = __LERP__, alive = true, raf = 0, cur = 0, target = 0;
  curtain.classList.add("fp-js");

  function findScroller() {            // Streamlit scrolls inside its main section, not the window
    var sels = ['[data-testid="stMain"]', "section.main", '[data-testid="stAppViewContainer"]'];
    for (var i = 0; i < sels.length; i++) {
      var el = D.querySelector(sels[i]);
      if (!el) continue;
      var oy = P.getComputedStyle(el).overflowY;
      if ((oy === "auto" || oy === "scroll") && el.scrollHeight > el.clientHeight) return el;
    }
    return null;
  }
  var sc = findScroller(), src = sc || P;
  function clamp(x) { return x < 0 ? 0 : x > 1 ? 1 : x; }
  function seg(p, a, b) { return clamp((p - a) / (b - a)); }
  function ease(t) { return 1 - Math.pow(1 - t, 4); }        // close to cubic-bezier(0.22, 1, 0.36, 1)

  function measure() {
    var top = head.getBoundingClientRect().top - (sc ? sc.getBoundingClientRect().top : 0);
    var span = hero.offsetHeight - head.offsetHeight;          // fp_head's top on the first frame
    target = span > 0 ? clamp(1 - top / span) : 1;
  }
  function render(p) {
    var h = ease(seg(p, 0, 0.55));
    headline.style.opacity = String(1 - h);
    headline.style.transform = "translate3d(0," + (-6 * h).toFixed(3) + "vh,0)";
    head.style.opacity = String(ease(seg(p, 0.35, 0.95)));
    if (cue) cue.style.opacity = String(1 - seg(p, 0, 0.08));
    var k = 1 - ease(p);                                      // slanted edge and stripe -> 4px hairline
    hero.style.setProperty("--fp-s", (__SLANT__ * k).toFixed(3) + "vh");
    hero.style.setProperty("--fp-t", (4 + (__STRIPE__ - 4) * k).toFixed(3) + "px");
    if (bar) bar.style.opacity = p >= 0.98 ? "" : String(seg(p, 0.96, 0.98));
  }
  function tick() {
    raf = 0;
    if (!alive) return;
    if (!curtain.isConnected) { destroy(); return; }
    cur += (target - cur) * LERP;
    if (Math.abs(target - cur) < 0.0005) cur = target;
    render(cur);
    if (cur !== target) raf = P.requestAnimationFrame(tick);
  }
  function onScroll() {
    if (!alive) return;
    if (!curtain.isConnected) { destroy(); return; }
    measure();
    if (!raf) raf = P.requestAnimationFrame(tick);
  }
  function destroy() {
    if (!alive) return;
    alive = false;
    if (raf) P.cancelAnimationFrame(raf);
    src.removeEventListener("scroll", onScroll);
    P.removeEventListener("resize", onScroll);
    [headline, head, cue].forEach(function (el) { if (el) { el.style.opacity = ""; el.style.transform = ""; } });
    hero.style.removeProperty("--fp-s");
    hero.style.removeProperty("--fp-t");
    if (bar) bar.style.opacity = "";
    curtain.classList.remove("fp-js");
    if (P.__fpHero === api) P.__fpHero = null;
  }
  var api = { destroy: destroy };
  P.__fpHero = api;
  window.addEventListener("pagehide", destroy);
  src.addEventListener("scroll", onScroll, { passive: true });
  P.addEventListener("resize", onScroll, { passive: true });
  measure(); cur = target; render(cur);
})();
</script></body></html>"""


def hero_js(lerp: float = 0.12) -> str:
    """Page for st.components.v1.html(..., height=0): the scroll-event fallback of the hero."""
    return (_HERO_JS.replace("__LERP__", json.dumps(lerp)).replace("__SLANT__", HERO_SLANT.removesuffix("vh"))
            .replace("__STRIPE__", HERO_STRIPE.removesuffix("px")))


# (question, answer) of the FAQ panel. Edit the texts here, in one place.
FAQ: List[Tuple[str, str]] = [
    ("Why don't you invest in Swiss bonds?",
     "Swiss Confederation bonds are very safe, but today they yield very little: after inflation their "
     "return is close to zero, sometimes negative. In our portfolio the prudent part is held in US bonds "
     "with currency hedging. Thanks to the hedge, their return in francs is close to that of a Swiss bond, "
     "plus the extra yield that US bonds have historically offered. In addition, for ETFs listed in Zurich "
     "we do not have complete data (dividends included) before 2013. Adding Swiss bonds is a possible "
     "future development."),
    ("What is the safe withdrawal rate, and why 4%?",
     "It is the share of your wealth that you plan to spend each year once you reach financial "
     "independence. 4% is a widely used rule, but it was studied for retirements of about 30 years. If you "
     "plan to stop working very early, a lower rate (3-3.5%) is more prudent: the capital you need is "
     "higher, but the risk of running out of money is lower. You can change it in the questionnaire."),
    ('What does "probability of FIRE" mean?',
     "We simulate 10,000 possible future paths of the markets and count in how many of them your wealth "
     "reaches the FIRE capital at the age you chose. A 75% probability means the goal is reached in 3 "
     "scenarios out of 4. It is not a guarantee: it is an estimate based on assumptions."),
    ("Why does the portfolio become more prudent over time?",
     "At the beginning you still have many years of saving ahead: if markets fall, you have time and new "
     "contributions to recover. As you get closer to your goal you have more to lose and less time to "
     "recover, so the portfolio gradually reduces its risk. This path is called the glide path and you can "
     "follow it in the Portfolio tab."),
    ("Why not put everything in the investment that returned the most?",
     "Because the past does not guarantee the future. Concentrating everything on what did best means "
     "betting that it will keep doing so. Our method repeats the optimisation on 1,000 plausible scenarios "
     "and averages the results: the outcome is a more diversified and more stable portfolio."),
    ("Why is gold limited to 15% and every investment to 30%?",
     "For diversification: no single asset class should dominate the portfolio. Gold had an exceptional "
     "return over the last twenty years, but it pays neither dividends nor interest, so we do not want the "
     "optimisation to give it too much weight. If you have different preferences, you can set your own "
     "minimums and maximums."),
    ("Can I exclude an asset class or require a minimum share?",
     'Yes. By answering "Yes" to the question about investment preferences, you can choose a minimum and a '
     "maximum for each asset class. With a maximum of 0% the class is excluded. The app checks that your "
     "rules are compatible before computing the plan."),
    ("What is currency hedging, and should I turn it on?",
     "Most of our ETFs are in US dollars. If the dollar loses value against the franc, you lose money even "
     "when the investments go up. Hedging removes almost all of this risk. In exchange, you give up the "
     "difference between US and Swiss interest rates, which has been between one and two percentage points "
     "per year on average. It is on by default: it makes the portfolio more stable, especially the bond "
     "part."),
    ("Are the expected returns guaranteed?",
     "No. They are historical averages from 2004 to today, a period that was particularly favourable for "
     "US equities and gold, so they are probably optimistic."),
]

# Disclaimer page: bold intro, then (title, text) sections, then the contact block. Edit the texts here.
DISCLAIMER_INTRO = ("Last updated: November 28, 2026. FIRE Planner is an educational tool. The information and "
                    "results it provides are for educational and informational purposes only. They are not "
                    "financial, investment, tax or legal advice.")
DISCLAIMER: List[Tuple[str, str]] = [
    ("Not financial advice",
     "FIRE Planner helps you understand financial concepts and explore a plan for financial independence. "
     "However: we are not financial advisors or investment advisors; we do not give personalised advice or "
     "recommendations; the results are based on standard methods and on the inputs you provide, and we do "
     "not know your complete financial situation, goals or tolerance for risk; using the app does not "
     "create any advisory or fiduciary relationship. Before making financial decisions, consult a "
     "qualified, licensed professional who can review your whole situation."),
    ("How the results are produced",
     "The app uses historical monthly returns of nine ETFs (from December 2004), converted into real Swiss "
     "francs, to estimate expected returns and risk. It builds a diversified portfolio and then simulates "
     "10,000 possible future paths of your wealth. Because of this: all results are estimates based on a "
     "simplified model; expected returns are based on historical data and are not forecasts; past "
     "performance does not guarantee future results; the probability of reaching FIRE and the probability "
     "that your money lasts are outputs of a simulation, not guarantees."),
    ("Main assumptions and limitations",
     "The model assumes constant savings and spending in today's Swiss francs, a fixed safe withdrawal rate "
     "and a fixed expected inflation chosen by you or by default, and independent yearly returns. It does "
     "not include taxes, pension schemes (such as AVS or LPP), transaction costs, changes in income, job "
     "loss, health or family events. Currency hedging is approximated and only covers the US dollar against "
     "the Swiss franc: some assets still carry the risk of other local currencies. Real markets can behave "
     "very differently from the simulated ones, including larger losses and longer downturns."),
    ("Investment risks",
     "All investments carry risk, including the possible loss of the capital invested. Before investing, "
     "consider your objectives, your time horizon, your need for liquidity, the fees and costs of the "
     "products and the importance of diversification. Market prices can fall significantly and there is no "
     "guarantee that they will recover."),
    ("Taxes and pensions",
     "The app is not a tax advisor and does not account for your personal tax situation or your pension "
     "arrangements. Tax rules are complex and change over time. Consult a qualified tax professional before "
     "making decisions that may have tax consequences."),
    ("Data sources",
     "Market, exchange-rate, interest-rate and inflation data come from third-party public sources (Yahoo "
     "Finance, the Swiss National Bank and FRED) and may contain errors, gaps or delays. We do not guarantee "
     "their accuracy or completeness."),
    ("No guarantee of results",
     "We make no representation or warranty about the accuracy or completeness of the information in the "
     "app, about your ability to reach a specific financial result, about the performance of any investment "
     "or strategy, or about the suitability of any strategy for you. Your actual results depend on many "
     "factors, including your income, expenses, investment choices, market conditions and discipline."),
    ("Personal responsibility",
     "By using the app you acknowledge that you are responsible for your own financial decisions, that you "
     "will not rely only on this tool for your planning, that you will seek professional advice before "
     "major decisions and that you understand the risks of investing."),
    ("Changes to the app",
     "The app, its assumptions and its content may be updated, modified or discontinued at any time without "
     "notice."),
    ("Limitation of liability",
     "To the fullest extent permitted by law, the authors of this app are not liable for any loss, damage or "
     "consequence arising from the use of the app, from reliance on its results, from decisions taken on "
     "the basis of its content, from errors or omissions, from investment losses or missed opportunities, "
     "or from tax liabilities."),
    ("Geographic scope",
     "The app is designed for investors whose reference currency is the Swiss franc and uses Swiss "
     "inflation data. If you are in a different situation, the results may not be applicable to you."),
    ("Acknowledgment",
     "By using FIRE Planner you confirm that you have read and understood this disclaimer and accept it."),
]
DISCLAIMER_CONTACT_LINE = "For questions about this disclaimer or the app:"
DISCLAIMER_CONTACTS: List[Tuple[str, str]] = [
    ("Luigi Dimonte", "luigi.dimonte@unil.ch"),
    ("Matteo Fantozzi", "matteo.fantozzi@unil.ch"),
    ("Alessandra Failla", "alessandra.failla@unil.ch"),
    ("Omar Jebril Oueslati", "omarjebril.oueslati@unil.ch"),
]
RESULTS_NOTE = "Educational project, not financial advice. Results are estimates, not guarantees."


def header(title: str, lead: str, hero: bool = False, actions: Optional[Callable[[], None]] = None) -> None:
    """Burgundy header: title, then the rotating intro paragraph / FIRE facts. With hero=True (first
    landing screen) the header starts as the full-screen opening hero and collapses into itself."""
    swiss_flag_svg = (
        f'<svg viewBox="0 0 32 32" xmlns="http://www.w3.org/2000/svg" '
        f'role="img" aria-label="Switzerland">'
        f'<rect width="32" height="32" fill="{SWISS_RED}"/>'
        f'<rect x="13" y="6" width="6" height="20" fill="{HERO_TEXT}"/>'
        f'<rect x="6" y="13" width="20" height="6" fill="{HERO_TEXT}"/>'
        f'</svg>'
    )
    with st.container(key="fp_hero"):
        if hero:
            st.markdown(hero_html(), unsafe_allow_html=True)
        with st.container(key="fp_head"):
            st.markdown(
                f'<div class="fp-hero-title-row">'
                f'<div class="fp-hero-swiss-cross">{swiss_flag_svg}</div>'
                f'<div class="fp-hero-title">{title}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            components.html(rotator_html(lead), height=160)
            if actions is not None:                   # FAQ / Disclaimer, right of the facts (under them on mobile)
                with st.container(key="fp_actions", horizontal=True, horizontal_alignment="right",
                                  vertical_alignment="center"):
                    actions()
    if hero:
        st.markdown(hero_cue_html(), unsafe_allow_html=True)