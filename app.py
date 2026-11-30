
import html
import io
import itertools
import re
import urllib.parse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from config import CHART_DIR, DOCS_DIR, FINAL_MIN_SUPPORT, MIN_CONFIDENCE, MIN_LIFT, OUT_DIR, ROOT
from recommender import load_rules, recommend

st.set_page_config(page_title="Crossify | Cross-Selling Dashboard", page_icon="🛒", layout="wide",
                   initial_sidebar_state="auto")


SIDEBAR, ACCENT, BG, CARD, TEXT = "#5c5280", "#7b6fa0", "#eee9f7", "#fdfbff", "#5c5280"

ICONS = {
    "cart": '<circle cx="8" cy="21" r="1"/><circle cx="19" cy="21" r="1"/><path d="M2.05 2.05h2l2.66 12.42a2 2 0 0 0 2 1.58h9.78a2 2 0 0 0 1.95-1.57l1.65-7.43H5.12"/>',
    "dashboard": '<rect x="3" y="3" width="7" height="9" rx="1"/><rect x="14" y="3" width="7" height="5" rx="1"/><rect x="14" y="12" width="7" height="9" rx="1"/><rect x="3" y="16" width="7" height="5" rx="1"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M7 16v-5"/><path d="M12 16V7"/><path d="M17 16v-8"/>',
    "clipboard": '<rect x="8" y="2" width="8" height="4" rx="1"/><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><path d="M9 12h6"/><path d="M9 16h6"/>',
    "rules": '<path d="M11 12H3"/><path d="M16 6H3"/><path d="M16 18H3"/><path d="M18 9v6"/><path d="M21 12h-6"/>',
    "sparkles": '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/><path d="M19 3v4"/><path d="M21 5h-4"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "rows": '<path d="M4 6h16"/><path d="M4 12h16"/><path d="M4 18h16"/>',
    "compass": '<circle cx="12" cy="12" r="10"/><path d="m16.2 7.8-2.1 6.3-6.3 2.1 2.1-6.3z"/>',
    "bag": '<path d="M6 2 3 6v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2V6l-3-4z"/><path d="M3 6h18"/><path d="M16 10a4 4 0 0 1-8 0"/>',
    "book": '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>',
    "u": '<path d="M5 3v8a7 7 0 0 0 14 0V3"/>',
    "basket": '<path d="m15 11-1-9"/><path d="m19 11-4-7"/><path d="M2 11h20"/><path d="m3.5 11 1.6 7.4a2 2 0 0 0 2 1.6h9.8a2 2 0 0 0 2-1.6l1.7-7.4"/><path d="m4.5 11 4-7"/><path d="m9 11 1-9"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "inbox": '<path d="M22 12h-6l-2 3h-4l-2-3H2"/><path d="M5.45 5.11 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11z"/>',
    "trend": '<path d="m22 17-8.5-8.5-5 5L2 7"/><path d="M16 17h6v-6"/>',
}


def svg(name, size=20, color="currentColor"):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICONS[name]}</svg>')


def svg_uri(name, color):
    raw = (f'<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" '
           f'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')
    return "data:image/svg+xml;utf8," + urllib.parse.quote(raw)


THEME_FILE = ROOT / ".streamlit" / "config.toml"
THEME_TOML = (f'[theme]\nbase = "light"\nprimaryColor = "{ACCENT}"\nbackgroundColor = "{BG}"\n'
              f'secondaryBackgroundColor = "{CARD}"\ntextColor = "{TEXT}"\n\n[browser]\ngatherUsageStats = false\n')
theme_note = ""
if str(st.get_option("theme.primaryColor") or "").lower() != ACCENT:      # the theme file is missing or not loaded yet
    if not THEME_FILE.exists():
        try:
            THEME_FILE.parent.mkdir(exist_ok=True)
            THEME_FILE.write_text(THEME_TOML, encoding="utf-8")
            theme_note = "The Crossify theme file (.streamlit/config.toml) was just created."
        except OSError:
            theme_note = "The Crossify theme file (.streamlit/config.toml) is missing."
    else:
        theme_note = "The Crossify theme file is not loaded yet."

PAGES = {
    "Overview": ("dashboard", "Key numbers from data cleaning to the final rules"),
    "Charts": ("chart", "Exploratory analysis of the cleaned sales data"),
    "Frequent Itemsets": ("clipboard", "Products that are often bought together"),
    "Association Rules": ("rules", "If a customer buys A, how likely are they to buy B?"),
    "Recommender": ("sparkles", "Get cross-selling suggestions for a product"),
    "Evaluation": ("activity", "How well do the rules predict real purchases?"),
}

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
:root{--sidebar:__SIDEBAR__;--accent:__ACCENT__;--bg:__BG__;--card:__CARD__;--text:__TEXT__;--muted:#857ca6;--line:#d8d0ea;--zebra:#f5f1fb}
.stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp div[data-baseweb], .stApp textarea{font-family:'Poppins','Segoe UI',system-ui,-apple-system,sans-serif !important}
:root, .stApp{color-scheme:light}
.stApp{background:var(--bg);color:var(--text)}
[data-testid="stDecoration"], [data-testid="stStatusWidget"], [data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"], .stDeployButton, footer, #MainMenu{display:none !important}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"]{position:fixed;top:14px;left:12px;z-index:100000;color:var(--sidebar);background:var(--card);border:1.5px solid var(--accent);border-radius:10px}
[data-testid="stExpandSidebarButton"] *, [data-testid="collapsedControl"] *{color:var(--sidebar) !important}
header[data-testid="stHeader"]{background:transparent;height:2.5rem}
[data-testid="stMainBlockContainer"], .block-container{padding:0 2rem 3rem 2rem !important;max-width:1560px}
h1,h2,h3,h4{color:var(--text)}
[data-testid="stElementContainer"]:has(style), .element-container:has(style){display:none}
a{color:var(--accent)}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"]{background:var(--sidebar);border-right:0}
@media (min-width:769px){section[data-testid="stSidebar"]{width:250px !important;min-width:250px !important}}
section[data-testid="stSidebar"] > div{background:var(--sidebar)}
[data-testid="stSidebarContent"]{padding:0 0 1.2rem 0}
[data-testid="stSidebarHeader"]{height:0;min-height:0;padding:0}
[data-testid="stSidebarCollapseButton"]{position:absolute;right:.4rem;top:1rem;z-index:5}
[data-testid="stSidebarCollapseButton"] button{color:#fff}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.4rem}
.brand{display:flex;align-items:center;gap:12px;padding:22px 24px 20px 24px;border-bottom:1px solid rgba(255,255,255,.28)}
.brand-logo{width:38px;height:38px;border-radius:10px;background:var(--card);color:var(--sidebar);display:flex;align-items:center;justify-content:center;flex:none}
.brand-name{color:#fff;font-weight:600;font-size:16px;line-height:1.2}
.brand-sub{color:rgba(255,255,255,.75);font-size:11.5px;line-height:1.3}
.nav-label{color:rgba(255,255,255,.7);font-size:11px;font-weight:500;letter-spacing:.1em;padding:22px 24px 8px 24px}
/* navigation: newer Streamlit (react-aria radio) and older Streamlit (baseweb radio) */
section[data-testid="stSidebar"] [data-testid="stRadioGroup"], section[data-testid="stSidebar"] div[role="radiogroup"]{gap:2px;width:100%}
section[data-testid="stSidebar"] [data-testid="stRadioOption"], section[data-testid="stSidebar"] label[data-baseweb="radio"]{width:100%;margin:0;padding:11px 24px;cursor:pointer;border-radius:0;transition:background .15s;display:flex;align-items:center;box-sizing:border-box}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div{width:100%}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div{display:flex;width:100%}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child{display:none}
section[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child{display:none}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] p, section[data-testid="stSidebar"] label[data-baseweb="radio"] p{color:#fff !important;font-size:14px;font-weight:500;margin:0;display:flex;align-items:center;gap:12px}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] p::before, section[data-testid="stSidebar"] label[data-baseweb="radio"] p::before{content:"";width:20px;height:20px;flex:none;background-repeat:no-repeat;background-position:center;background-size:contain}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover, section[data-testid="stSidebar"] label[data-baseweb="radio"]:hover{background:rgba(255,255,255,.1)}
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"], section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked){background:var(--accent)}
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p, section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) p{font-weight:600}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:focus-visible), section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:focus-visible){outline:2px solid #fff;outline-offset:-2px}
__NAV_ICONS__
.side-status{margin:26px 24px 8px 24px;padding-top:16px;border-top:1px solid rgba(255,255,255,.28)}
.side-status-title{color:rgba(255,255,255,.7);font-size:11px;font-weight:500;letter-spacing:.1em;margin-bottom:10px}
.side-row{display:flex;align-items:center;gap:8px;color:#fff;font-size:12.5px;line-height:1.9}
.dot{width:8px;height:8px;border-radius:50%;flex:none}
.dot.ok{background:#7fe0a8}.dot.bad{background:#ff9b9b}
.side-note{color:rgba(255,255,255,.7);font-size:11.5px;line-height:1.5;margin:10px 0 18px 0}
section[data-testid="stSidebar"] .stButton{padding:0 24px}
section[data-testid="stSidebar"] .stButton > button{width:100%;background:transparent;color:#fff;border:1.5px solid rgba(255,255,255,.6);border-radius:10px}
section[data-testid="stSidebar"] .stButton > button:hover{background:rgba(255,255,255,.14);border-color:#fff;color:#fff}

/* ---------- top bar ---------- */
.topbar{display:flex;justify-content:space-between;align-items:center;gap:24px;background:var(--card);border-bottom:1px solid var(--accent);
  margin:0 -2rem 1.6rem -2rem;padding:22px 2rem}
.topbar-title{font-size:22px;font-weight:600;line-height:1.2;color:var(--text)}
.topbar-sub{font-size:12.5px;color:var(--muted);margin-top:2px}
.topbar-right{font-size:20px;font-weight:600;color:var(--text);text-align:right}

/* ---------- cards, KPIs, section titles ---------- */
.section-title{font-size:17px;font-weight:600;color:var(--text);margin:26px 0 12px 0}
.section-title:first-child{margin-top:4px}
.page-heading{font-size:26px;font-weight:600;color:var(--text);margin:4px 0 14px 0}
.kpi-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:24px 28px;margin-bottom:8px}
.kpi{background:var(--card);border:1.5px solid var(--accent);border-radius:16px;padding:18px 22px 16px 22px;min-height:112px;transition:box-shadow .2s,transform .2s}
.kpi:hover{box-shadow:0 8px 22px rgba(92,82,128,.18);transform:translateY(-1px)}
.kpi-top{display:flex;align-items:center;gap:9px;color:var(--muted);font-size:13.5px;font-weight:500}
.kpi-value{font-size:30px;font-weight:600;color:var(--text);margin-top:6px;line-height:1.25}
.kpi-note{display:flex;align-items:center;gap:6px;font-size:12px;color:var(--muted);margin-top:4px}
div[class*="st-key-card_"]{background:var(--card);border:1.5px solid var(--accent) !important;border-radius:16px;padding:14px 16px}
div[class*="st-key-card_"] img{border-radius:8px}
[data-testid="stForm"]{background:var(--card);border:1.5px solid var(--accent);border-radius:16px;padding:18px 20px}
[data-testid="stExpander"] details{background:var(--card);border:1.5px solid var(--accent);border-radius:12px}
[data-testid="stExpander"] summary p{font-weight:600}
div[class*="st-key-card_"] h1{font-size:22px;margin:.2rem 0 .8rem 0}
div[class*="st-key-card_"] h2{font-size:18px;margin:1.1rem 0 .5rem 0}
div[class*="st-key-card_"] h3{font-size:16px}
div[class*="st-key-card_"] p, div[class*="st-key-card_"] li{font-size:14px;line-height:1.65}
.caption-box{background:var(--zebra);border-left:4px solid var(--accent);border-radius:8px;padding:10px 14px;margin-top:10px;font-size:13px;line-height:1.55;color:var(--text)}
.note{background:var(--card);border:1.5px solid var(--accent);border-left:6px solid var(--accent);border-radius:12px;padding:14px 18px;font-size:14px;line-height:1.6;margin:16px 0}
.empty{background:var(--card);border:1.5px dashed var(--accent);border-radius:16px;padding:34px 24px;text-align:center;color:var(--text)}
.empty .ico{color:var(--accent);margin-bottom:8px}
.empty .t{font-weight:600;font-size:16px;margin-bottom:4px}
.empty .d{font-size:13.5px;color:var(--muted);line-height:1.6}
.empty code{background:var(--zebra);padding:2px 8px;border-radius:6px;color:var(--text)}
.count{font-size:13px;color:var(--muted);margin:2px 0 10px 2px}

/* ---------- tables ---------- */
.table-card{background:var(--card);border:1.5px solid var(--accent);border-radius:16px;overflow:hidden}
.table-scroll{overflow:auto;scrollbar-gutter:stable;scrollbar-color:var(--accent) #e3dcf2}
.table-scroll::-webkit-scrollbar{width:14px;height:14px}
.table-scroll::-webkit-scrollbar-track{background:#e3dcf2;border-left:1px solid var(--line)}
.table-scroll::-webkit-scrollbar-thumb{background:var(--accent);border-radius:99px;border:3px solid #e3dcf2}
.table-foot{display:flex;align-items:center;gap:8px;padding:9px 16px;background:var(--zebra);border-top:1.5px solid var(--accent);font-size:12.5px;color:var(--muted)}
table.xt{width:100%;border-collapse:separate;border-spacing:0;font-size:13.5px;border:0}
table.xt th, table.xt td{border:0 !important;border-radius:0}
table.xt th{position:sticky;top:0;z-index:1;background:var(--accent);color:#fff;font-weight:600;text-align:left;padding:12px 16px;white-space:nowrap}
table.xt td{padding:10px 16px;border-top:1px solid var(--line) !important;color:var(--text);vertical-align:middle;background:transparent}
table.xt tbody tr:nth-child(even) td{background:var(--zebra)}
table.xt tbody tr:hover td{background:#ece6f8}
table.xt .num{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums;width:1%}
table.xt th.num{text-align:right}
.cellbar{display:flex;align-items:center;justify-content:flex-end;gap:10px}
.cellbar b{font-weight:500;min-width:44px;text-align:right}
.cellbar i{display:block;height:7px;width:70px;border-radius:99px;background:#e3dcf2;position:relative;overflow:hidden}
.cellbar i u{position:absolute;left:0;top:0;bottom:0;background:var(--accent);border-radius:99px}

/* ---------- widgets ---------- */
[data-testid="stWidgetLabel"] p{color:var(--text);font-weight:600;font-size:14.5px}
[data-testid="stTextInputRootElement"], [data-testid="stTextInput"] div[data-baseweb="input"]{background:var(--accent) !important;border:none !important;border-radius:999px;min-height:46px;position:relative}
[data-testid="stTextInputField"], [data-testid="stTextInput"] input{background:transparent !important;color:#fff !important;padding-left:46px !important;font-size:14px;-webkit-text-fill-color:#fff}
[data-testid="stTextInputField"]::placeholder, [data-testid="stTextInput"] input::placeholder{color:rgba(255,255,255,.88) !important;-webkit-text-fill-color:rgba(255,255,255,.88)}
[data-testid="stTextInputRootElement"]::before, [data-testid="stTextInput"] div[data-baseweb="input"]::before{content:"";position:absolute;left:16px;top:50%;width:18px;height:18px;margin-top:-9px;z-index:2;background:url("__SEARCH__") no-repeat center/contain}
/* dropdowns: newer Streamlit (react-aria) and older Streamlit (baseweb) */
[data-testid="stSelectbox"] div[role="group"], [data-testid="stMultiSelect"] div[role="group"], div[data-baseweb="select"] > div{background:var(--card) !important;border:1.5px solid var(--accent) !important;border-radius:10px !important;min-height:44px;box-shadow:none !important;color:var(--text)}
[data-testid="stSelectbox"] div[role="group"]:focus-within, [data-testid="stMultiSelect"] div[role="group"]:focus-within{border-color:var(--sidebar) !important;box-shadow:0 0 0 3px #cfc6ea !important}
[data-testid="stSelectbox"] input, [data-testid="stMultiSelect"] input{background:transparent !important;color:var(--text) !important;-webkit-text-fill-color:var(--text) !important;caret-color:var(--text)}
[data-testid="stSelectbox"] button, [data-testid="stMultiSelect"] button, div[data-baseweb="select"] svg{color:var(--accent) !important;fill:currentColor}
div[data-baseweb="select"] span, div[data-baseweb="select"] div{color:var(--text)}
[data-testid$="VirtualDropdown"], [data-baseweb="popover"] > div, [role="listbox"]{background:var(--card) !important;color:var(--text) !important}
[data-testid$="VirtualDropdown"], [data-baseweb="popover"] > div{border:1.5px solid var(--accent) !important;border-radius:12px !important;box-shadow:0 12px 28px rgba(92,82,128,.22) !important}
[role="option"], [role="option"] *{color:var(--text) !important}
[role="option"]:hover, [role="option"][data-focused="true"], [role="option"][aria-selected="false"]:hover{background:var(--zebra) !important}
[role="option"][data-selected="true"], [role="option"][aria-selected="true"]{background:var(--accent) !important}
[role="option"][data-selected="true"] *, [role="option"][aria-selected="true"] *{color:#fff !important}
span[data-tag], span[data-baseweb="tag"]{background:var(--sidebar) !important;color:#fff !important;border-radius:8px !important}
span[data-tag] *, span[data-baseweb="tag"] *{color:#fff !important}
[data-testid="stSlider"] [role="slider"], [data-testid="stSlider"] div:has(> [data-testid="stSliderThumbValue"]), [data-testid="stSlider"] div:has(> input[type="range"]){background-color:var(--sidebar) !important;box-shadow:none}
[data-testid="stSlider"] input[type="range"]{background:transparent !important}
[data-testid="stSlider"] div[role="group"] > div > div:first-child{box-shadow:inset 0 0 0 1px #b9b0d4;border-radius:99px}
[data-testid="stSlider"] [data-testid="stSliderThumbValue"], [data-testid="stSlider"] [data-testid="stTickBarMin"], [data-testid="stSlider"] [data-testid="stTickBarMax"]{color:var(--text);font-size:12.5px}
.stButton > button, [data-testid="stFormSubmitButton"] button, [data-testid="stDownloadButton"] button{border-radius:10px;border:1.5px solid var(--accent);background:var(--card);color:var(--text);font-weight:600;padding:.5rem 1.4rem;min-height:44px}
.stButton > button:hover, [data-testid="stDownloadButton"] button:hover{background:var(--zebra);border-color:var(--sidebar);color:var(--sidebar)}
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] button{background:var(--sidebar) !important;color:#fff !important;border-color:var(--sidebar) !important}
.stButton > button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] button:hover{background:var(--accent) !important;border-color:var(--accent) !important;color:#fff !important}
button:focus-visible, input:focus-visible, [role="slider"]:focus-visible{outline:3px solid #b7abe0 !important;outline-offset:2px}
[data-testid="stCheckbox"] label p{font-weight:600;font-size:14px}
[data-testid="stAlert"]{border-radius:12px;background:var(--card) !important;border:1.5px solid var(--accent) !important;border-left:6px solid var(--accent) !important}
[data-testid="stAlert"] *{color:var(--text) !important;background-color:transparent !important}

/* ---------- recommender ---------- */
.rec-list{margin-bottom:18px;display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:14px;margin-top:6px}
.rec-card{display:flex;align-items:center;gap:18px;background:var(--card);border:1.5px solid var(--accent);border-radius:16px;padding:16px 20px;transition:box-shadow .2s}
.rec-card:hover{box-shadow:0 8px 22px rgba(92,82,128,.18)}
.rec-rank{width:40px;height:40px;border-radius:12px;background:var(--sidebar);color:#fff;font-weight:600;display:flex;align-items:center;justify-content:center;flex:none}
.rec-name{font-size:16px;font-weight:600;color:var(--text)}
.rec-why{font-size:13px;color:var(--muted);margin-top:3px;line-height:1.5}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}
.chip{background:var(--zebra);border:1px solid var(--line);border-radius:99px;padding:3px 12px;font-size:12.5px;font-weight:500;color:var(--text)}

@media (max-width:1100px){.kpi-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.topbar-right{display:none}}
@media (max-width:640px){.kpi-grid{grid-template-columns:1fr}.topbar{margin-left:-1rem;margin-right:-1rem;padding:16px 1rem 16px 4rem}
  [data-testid="stMainBlockContainer"], .block-container{padding:0 1rem 2rem 1rem !important}}
"""
nav_css = "\n".join(
    f'section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child({i + 1}) p::before, '
    f'section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-child({i + 1}) p::before'
    f'{{background-image:url("{svg_uri(icon, "#ffffff")}")}}'
    for i, (icon, _) in enumerate(PAGES.values()))
st.markdown("<style>" + CSS.replace("__SIDEBAR__", SIDEBAR).replace("__ACCENT__", ACCENT).replace("__BG__", BG)
            .replace("__CARD__", CARD).replace("__TEXT__", TEXT).replace("__NAV_ICONS__", nav_css)
            .replace("__SEARCH__", svg_uri("search", "#ffffff")) + "</style>", unsafe_allow_html=True)



def h(markup):
    return re.sub(r">\s+<", "><", markup).strip()


def esc(value):
    return html.escape(str(value))


def show_html(markup):
    st.markdown(h(markup), unsafe_allow_html=True)


_card_ids = itertools.count()


def card():
    return st.container(border=True, key=f"card_{next(_card_ids)}")


def section_title(text):
    show_html(f'<div class="section-title">{esc(text)}</div>')


def empty_state(title, text, icon="inbox"):
    show_html(f'<div class="empty"><div class="ico">{svg(icon, 38)}</div><div class="t">{esc(title)}</div>'
              f'<div class="d">{text}</div></div>')


def missing(name, who):
    empty_state("Data not found",
                f"<code>outputs/{esc(name)}</code> was not found ({esc(who)}).<br>Run <code>python run_all.py</code> "
                "to create it, or ask that member for the file.")


def kpi(icon, label, value, note=""):
    note_html = f'<div class="kpi-note">{note}</div>' if note else ""
    return (f'<div class="kpi"><div class="kpi-top">{svg(icon, 18)}<span>{esc(label)}</span></div>'
            f'<div class="kpi-value">{esc(value)}</div>{note_html}</div>')


def pretty_value(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{int(number):,}" if number == int(number) else f"{number:,.2f}"


def html_table(df, height=430, bars=None, num_cols=(), fmt=None, scroll_after=12):
    bars, fmt = bars or {}, fmt or {}
    num_cols = set(num_cols) | set(bars)
    head = "".join(f'<th class="{"num" if c in num_cols else ""}">{esc(c)}</th>' for c in df.columns)
    rows = []
    for record in df.itertuples(index=False):
        cells = []
        for col, value in zip(df.columns, record):
            text = fmt[col](value) if col in fmt else (f"{value:,}" if isinstance(value, (int, np.integer)) else str(value))
            if col in bars:
                width = 0 if bars[col] <= 0 else max(0, min(100, float(value) / bars[col] * 100))
                cells.append(f'<td class="num"><div class="cellbar"><b>{esc(text)}</b><i><u style="width:{width:.0f}%"></u></i></div></td>')
            else:
                cells.append(f'<td class="{"num" if col in num_cols else ""}">{esc(text)}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    scrolls = len(df) > scroll_after
    style = f' style="max-height:{height}px"' if scrolls else ""
    foot = (f'<div class="table-foot">{svg("rows", 14)}<span>{len(df):,} rows: scroll inside the table to see all of them</span></div>'
            if scrolls else "")
    show_html(f'<div class="table-card"><div class="table-scroll"{style}><table class="xt"><thead><tr>{head}</tr></thead>'
              f'<tbody>{"".join(rows)}</tbody></table></div>{foot}</div>')


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b9b0d4")
    ax.tick_params(colors=TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)


def show_figure(fig):
    buffer = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buffer, format="png", transparent=True, dpi=200, bbox_inches="tight")
    plt.close(fig)
    st.image(buffer.getvalue())



def _stamp(path):
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _read_csv(path, stamp, **kwargs):
    return pd.read_csv(path, **kwargs)


@st.cache_data(show_spinner=False)
def _read_excel(path, stamp, sheet):
    return pd.read_excel(path, sheet_name=sheet)


@st.cache_data(show_spinner=False)
def _basket_info(path, stamp):
    """Number of invoices and the product names, without loading the whole basket."""
    products = list(pd.read_csv(path, nrows=0).columns[1:])
    return len(pd.read_csv(path, usecols=[0])), products


@st.cache_data(show_spinner=False)
def _rules_as_sets(path, stamp):
    return load_rules(path)


def read_csv(name):
    path = OUT_DIR / name
    if not path.exists():
        return None
    try:
        return _read_csv(str(path), _stamp(path))
    except Exception as error:            # empty or damaged file: show a message instead of crashing
        st.error(f"Could not read {name}: {error}")
        return None


def read_sheet(name, sheet):
    path = OUT_DIR / name
    if not path.exists():
        return None
    try:
        return _read_excel(str(path), _stamp(path), sheet)
    except Exception:
        return None


def basket_info():
    path = OUT_DIR / "basket_onehot.csv"
    if not path.exists():
        return 0, []
    try:
        return _basket_info(str(path), _stamp(path))
    except Exception:
        return 0, []


def get_rules():
    path = OUT_DIR / "association_rules.csv"
    if not path.exists():
        return None
    try:
        return _rules_as_sets(str(path), _stamp(path))
    except Exception as error:
        st.error(f"Could not read association_rules.csv: {error}")
        return None


def slider(label, low, high, default, step, container=st):
    """A slider that does not crash when low == high (for example only one value in the data)."""
    low, high = float(low), float(high)
    if low >= high:
        container.caption(f"{label}: {low:g} (only one value in the data)")
        return low
    return container.slider(label, low, high, min(max(float(default), low), high), step)

REQUIRED = {"basket_onehot.csv": "Pearl", "frequent_itemsets.csv": "Julianne", "association_rules.csv": "MJ"}
OPTIONAL = {"dataset_summary.csv": "Dean", "data_quality.csv": "Dean", "minsupport_comparison.csv": "Julianne",
            "preprocessing_documentation.xlsx": "Pao", "outlier_documentation.xlsx": "Pearl",
            "evaluation_summary.csv": "Anne"}

start_page = st.query_params.get("page", "Overview")
if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = start_page if start_page in PAGES else "Overview"

with st.sidebar:
    show_html(f'<div class="brand"><div class="brand-logo">{svg("cart", 22)}</div><div><div class="brand-name">Crossify</div>'
              f'<div class="brand-sub">Apriori Market-Basket</div></div></div><div class="nav-label">MAIN</div>')
    page = st.radio("Navigation", list(PAGES), key="nav_page", label_visibility="collapsed")
    n_png = len(list(CHART_DIR.glob("*.png")))
    rows_html = "".join(
        f'<div class="side-row"><span class="dot {"ok" if (OUT_DIR / name).exists() else "bad"}"></span>{esc(name)}</div>'
        for name in REQUIRED)
    rows_html += f'<div class="side-row"><span class="dot {"ok" if n_png else "bad"}"></span>{n_png} chart image(s)</div>'
    show_html(f'<div class="side-status"><div class="side-status-title">DATA FILES</div>{rows_html}'
              f'<div class="side-note">Min support {FINAL_MIN_SUPPORT}<br>Confidence ≥ {MIN_CONFIDENCE} · lift &gt; {MIN_LIFT}</div></div>')
    if st.button("Reload data"):
        st.cache_data.clear()
        st.rerun()

st.query_params["page"] = page
page_icon, page_text = PAGES[page]
show_html(f'<div class="topbar"><div><div class="topbar-title">{esc(page)}</div><div class="topbar-sub">{esc(page_text)}</div></div>'
          f'<div class="topbar-right">E-Commerce Product Association and Cross-Selling Dashboard</div></div>')
if theme_note:
    st.info(f"{theme_note} To get the exact Crossify colours, stop the app (Ctrl+C in the terminal) and run "
            "`python -m streamlit run app.py` again from the project folder.")
if any(not (OUT_DIR / f).exists() for f in REQUIRED):
    st.warning("Some required files are missing (see the sidebar). Run `python run_all.py` to create them.")

def page_overview():
    before_after = read_sheet("preprocessing_documentation.xlsx", "Before_After_Summary")
    basket_summary = read_sheet("outlier_documentation.xlsx", "Basket_Summary")
    n_invoices, products = basket_info()
    itemsets = read_csv("frequent_itemsets.csv")
    rules_table = read_csv("association_rules.csv")
    cleaning = dict(zip(before_after["Metric"], before_after["Value"])) if before_after is not None else {}
    info = dict(zip(basket_summary["Metric"], basket_summary["Value"])) if basket_summary is not None else {}

    cleaned_note = ""
    cleaned = "n/a"
    if "Original row count" in cleaning and "Rows in cleaned dataset" in cleaning:
        raw, clean = int(cleaning["Original row count"]), int(cleaning["Rows in cleaned dataset"])
        cleaned, cleaned_note = f"{clean:,}", f'{svg("trend", 14)}<span>{clean - raw:,} vs {raw:,} raw</span>'
    na = "n/a"
    cards = [
        kpi("rows", "Cleaned Rows", cleaned, cleaned_note),
        kpi("compass", "Invoices (Baskets)", f"{n_invoices:,}" if n_invoices else na),
        kpi("bag", "Products", f"{len(products):,}" if products else na),
        kpi("book", "Strong Rules", f"{len(rules_table):,}" if rules_table is not None else na),
        kpi("clipboard", "Frequent Itemsets", f"{len(itemsets):,}" if itemsets is not None else na),
        kpi("u", "Minimum Support", f"{FINAL_MIN_SUPPORT}"),
        kpi("bag", "Avg Items Per Basket", f"{info['Average items per basket']}" if "Average items per basket" in info else na),
        kpi("basket", "Single-Item Baskets", f"{int(info['Single-item baskets']):,}" if "Single-item baskets" in info else na),
    ]
    show_html('<div class="kpi-grid">' + "".join(cards) + "</div>")

    left, right = st.columns(2, gap="large")
    with left:
        section_title("Dataset Summary")
        summary = read_csv("dataset_summary.csv")
        if summary is None:
            missing("dataset_summary.csv", "Dean")
        else:
            html_table(summary.rename(columns={summary.columns[0]: "Metric"}).assign(
                Value=lambda d: d["Value"].map(pretty_value)), height=420, num_cols=("Value",))
    with right:
        section_title("Data Quality Checks")
        quality = read_csv("data_quality.csv")
        if quality is None:
            missing("data_quality.csv", "Dean")
        else:
            html_table(quality.rename(columns={"Check": "Metric", "Count": "Value"}), height=420, num_cols=("Value",))

    section_title("Cleaning Results: Before and After")
    if before_after is None:
        missing("preprocessing_documentation.xlsx", "Pao")
    else:
        html_table(before_after.assign(Value=lambda d: d["Value"].map(pretty_value)), height=360, num_cols=("Value",))


CHART_TITLES = {"outliers_before": "Outliers Before Treatment", "outliers_before_after": "Outliers Before and After",
                "top10_products_quantity": "Top 10 Products by Quantity", "top10_products_revenue": "Top 10 Products by Revenue",
                "sales_trend": "Sales Trend", "basket_size_distribution": "Basket Size",
                "revenue_by_country": "Revenue by Country", "orders_by_weekday_hour": "Orders by Weekday and Hour"}
CHART_ORDER = ["outliers_before", "outliers_before_after", "top10_products_quantity", "top10_products_revenue",
               "sales_trend", "basket_size_distribution", "revenue_by_country", "orders_by_weekday_hour"]


def page_charts():
    pngs = [p for p in CHART_DIR.glob("*.png") if not p.name.startswith("eval_")]
    pngs.sort(key=lambda p: (CHART_ORDER.index(p.stem) if p.stem in CHART_ORDER else 99, p.stem))
    if not pngs:
        empty_state("No charts yet", "Dean's charts are created by <code>python run_all.py</code> and saved in the "
                    "<code>charts/</code> folder.", "chart")
        return
    columns = st.columns(2, gap="large")
    for i, png in enumerate(pngs):
        with columns[i % 2]:
            section_title(CHART_TITLES.get(png.stem, png.stem.replace("_", " ").title()))
            with card():
                st.image(str(png))
                notes = png.with_suffix(".txt")
                if notes.exists():
                    show_html(f'<div class="caption-box"><b>Interpretation:</b> {esc(notes.read_text(encoding="utf-8"))}</div>')


def page_itemsets():
    fi = read_csv("frequent_itemsets.csv")
    if fi is None:
        missing("frequent_itemsets.csv", "Julianne")
        return
    if fi.empty:
        empty_state("No frequent itemsets", "The file is empty. Try a lower min support in <code>config.py</code>.")
        return
    n_invoices, _ = basket_info()
    if n_invoices:
        fi["invoices"] = (fi["support"] * n_invoices).round().astype(int)

    f1, f2, f3 = st.columns([1.1, 1.1, 2.4], gap="large")
    sizes = sorted(fi["length"].unique())
    chosen = f1.multiselect("Itemset size", sizes, default=sizes)
    min_support = slider("Minimum support", fi["support"].min(), fi["support"].max(), fi["support"].min(), 0.005, f2)
    search = f3.text_input("Search for a product", placeholder="Type a product name")

    view = fi[fi["length"].isin(chosen) & (fi["support"] >= min_support - 1e-12)]
    if search:
        view = view[view["itemsets"].str.contains(search, case=False, regex=False, na=False)]
    view = view.sort_values(["support", "length"], ascending=[False, True])

    show_html(f'<div class="count">Showing {len(view):,} of {len(fi):,} itemsets</div>')
    if view.empty:
        empty_state("No itemsets match", "Try a lower minimum support, more itemset sizes, or a different search.", "search")
    else:
        table = view.rename(columns={"support": "Support", "itemsets": "Itemsets", "length": "Length", "invoices": "Invoices"})
        html_table(table.head(1000), height=430, bars={"Support": float(fi["support"].max())},
                   num_cols=("Length", "Invoices"), fmt={"Support": lambda v: f"{v:.3f}"})
        if len(view) > 1000:
            show_html('<div class="count">The table shows the first 1,000 rows. Download the CSV to get all of them.</div>')
        st.download_button("Download these itemsets (CSV)", view.to_csv(index=False), "frequent_itemsets_filtered.csv", "text/csv")

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        section_title("Top Itemsets")
        with card():
            if view.empty:
                st.caption("Nothing to chart.")
            else:
                top = view.head(15).iloc[::-1]
                fig, ax = plt.subplots(figsize=(8, 5.2))
                ax.barh([s if len(s) < 55 else s[:52] + "..." for s in top["itemsets"]], top["support"], color=ACCENT)
                ax.set_xlabel("Support")
                ax.set_title("Top itemsets by support")
                style_axes(ax)
                show_figure(fig)
    with right:
        section_title("Minimum Support Comparison")
        comparison = read_csv("minsupport_comparison.csv")
        if comparison is None:
            missing("minsupport_comparison.csv", "Julianne")
        else:
            nice = {"min_support": "Min Support", "min_invoices": "Min Invoices", "total_itemsets": "Total", "1-item": "1-Item",
                    "2-item": "2-Item", "3-item": "3-Item"}
            comparison = comparison.rename(columns=nice)
            html_table(comparison, height=300, num_cols=tuple(comparison.columns[1:]), fmt={"Min Support": lambda v: f"{v:g}"})


def page_rules():
    rules_table = read_csv("association_rules.csv")
    if rules_table is None:
        missing("association_rules.csv", "MJ")
        return
    if rules_table.empty:
        empty_state("No strong rules", "Try a lower min support in <code>config.py</code>, then re-run "
                    "<code>04_apriori.py</code> and <code>05_rules_recommender.py</code>.")
        return
    r1, r2, r3, r4 = st.columns([1, 1, 0.9, 2.2], gap="large")
    min_conf = slider("Minimum confidence", rules_table["confidence"].min(), rules_table["confidence"].max(),
                      rules_table["confidence"].min(), 0.05, r1)
    min_lift = slider("Minimum lift", rules_table["lift"].min(), rules_table["lift"].max(), rules_table["lift"].min(), 0.5, r2)
    sort_by = r3.selectbox("Sort by", ["lift", "confidence", "support"])
    search = r4.text_input("Search for a product", placeholder="Type a product name")

    view = rules_table[(rules_table["confidence"] >= min_conf - 1e-12) & (rules_table["lift"] >= min_lift - 1e-12)]
    if search:
        view = view[view["antecedents"].str.contains(search, case=False, regex=False, na=False)
                    | view["consequents"].str.contains(search, case=False, regex=False, na=False)]
    view = view.sort_values(sort_by, ascending=False)

    show_html(f'<div class="count">Showing {len(view):,} of {len(rules_table):,} rules</div>')
    if view.empty:
        empty_state("No rules match", "Lower the confidence or lift filters, or change the search.", "search")
        return
    shown = view[["antecedents", "consequents", "support", "confidence", "lift"]].rename(
        columns={c: c.capitalize() for c in ["antecedents", "consequents", "support", "confidence", "lift"]})
    html_table(shown.head(1000), height=430, bars={"Confidence": 1.0}, num_cols=("Support", "Lift"),
               fmt={"Support": lambda v: f"{v:.4f}", "Confidence": lambda v: f"{v:.2f}", "Lift": lambda v: f"{v:.2f}"})
    if len(view) > 1000:
        show_html('<div class="count">The table shows the first 1,000 rows. Download the CSV to get all of them.</div>')
    st.download_button("Download these rules (CSV)", view.to_csv(index=False), "association_rules_filtered.csv", "text/csv")

    best = view.iloc[0]
    show_html(f'<div class="note"><b>Strongest rule here:</b> customers who buy <b>{esc(best["antecedents"])}</b> also buy '
              f'<b>{esc(best["consequents"])}</b> in {best["confidence"]:.0%} of those baskets, {best["lift"]:.1f} times more often '
              f'than by chance (lift).</div>')

    left, right = st.columns([1.2, 1], gap="large")
    with left:
        section_title("Rules")
        with card():
            plot = view.sample(min(len(view), 5000), random_state=1)
            fig, ax = plt.subplots(figsize=(8, 4.8))
            points = ax.scatter(plot["support"], plot["confidence"], c=plot["lift"], cmap="viridis", alpha=0.85, s=24)
            cbar = fig.colorbar(points, label="lift")
            cbar.ax.yaxis.label.set_color(TEXT)
            cbar.ax.tick_params(colors=TEXT)
            ax.set_xlabel("Support")
            ax.set_ylabel("Confidence")
            ax.set_title("Rules: support vs confidence (colour = lift)")
            style_axes(ax)
            show_figure(fig)
    with right:
        section_title("How to Read the Numbers")
        show_html('<div class="note" style="margin-top:0"><b>Support</b>: share of all baskets that contain both products.<br><br>'
                  '<b>Confidence</b>: of the baskets with the first product, the share that also have the second.<br><br>'
                  '<b>Lift</b>: how many times more often they appear together than by chance. Above 1 means a real association.</div>')


def page_recommender():
    rules = get_rules()
    if rules is None:
        missing("association_rules.csv", "MJ")
        return
    if rules.empty:
        empty_state("No rules to recommend from", "Try a lower min support in <code>config.py</code>.")
        return
    _, basket_products = basket_info()
    with_rules = sorted({p for ant in rules["antecedents"] for p in ant})

    show_html('<div class="page-heading">Product Recommender</div>')
    only_with_rules = st.checkbox("Only show products that have recommendations", value=True, key="rec_only_rules",
                                  help="Untick to also see products without any rule (they show a friendly message).")
    options = with_rules if (only_with_rules or not basket_products) else sorted(basket_products)
    with st.form("rec_form"):
        a, b = st.columns([2.2, 1], gap="large")
        product = a.selectbox("Choose a product (you can type to search)", options, key="rec_product")
        top_n = b.slider("How many recommendations", 1, 10, 5, key="rec_top_n")
        submitted = st.form_submit_button("Recommend", type="primary")
    if submitted:
        st.session_state["rec_query"] = (product, top_n)

    query = st.session_state.get("rec_query")
    if not query:
        empty_state("Pick a product and press Recommend", "You will see the products that customers most often buy together with it.",
                    "sparkles")
        return
    chosen_product, chosen_n = query
    result = recommend(chosen_product, rules, top_n=chosen_n)
    section_title(f"Customers who buy {chosen_product} may also like")
    if not isinstance(result, pd.DataFrame):        # recommend() returns a friendly text message
        empty_state("No recommendations", esc(result), "search")
        return
    cards = []
    for rank, row in enumerate(result.itertuples(index=False), start=1):
        cards.append(
            f'<div class="rec-card"><div class="rec-rank">{rank}</div><div><div class="rec-name">{esc(row.Product)}</div>'
            f'<div class="rec-why">Bought together in {row.Confidence:.0%} of the baskets that contain {esc(chosen_product)}.</div>'
            f'<div class="chips"><span class="chip">Confidence {row.Confidence:.0%}</span><span class="chip">Lift {row.Lift:.1f}×</span>'
            f'<span class="chip">Support {row.Support:.3f}</span></div></div></div>')
    show_html('<div class="rec-list">' + "".join(cards) + "</div>")
    st.download_button("Download these recommendations (CSV)", result.to_csv(index=False),
                       "recommendations.csv", "text/csv")


def page_evaluation():
    summary = read_csv("evaluation_summary.csv")
    if summary is None:
        missing("evaluation_summary.csv", "Anne")
        return
    values = dict(zip(summary["Metric"], summary["Mean"]))

    def percent(metric):
        value = values.get(metric)
        return f"{value:.1%}" if value is not None else "n/a"

    show_html('<div class="kpi-grid">' + "".join([
        kpi("target", "Hit Rate@5, rules (basket)", percent("Hit Rate@5 - rules, basket-level")),
        kpi("target", "Hit Rate@5, rules (single item)", percent("Hit Rate@5 - rules, single-item (dashboard style)")),
        kpi("target", "Hit Rate@5, best sellers", percent("Hit Rate@5 - popularity baseline")),
        kpi("compass", "Coverage (basket)", percent("Coverage - rules, basket-level")),
    ]) + "</div>")
    show_html('<div class="note">Rules are built on the training invoices only and tested on held-out invoices: each product in a test '
              'basket is hidden once, and a hit means it appears in the top 5 recommendations. Values are averaged over several '
              'random splits. The best-seller baseline simply recommends the most popular products.</div>')

    left, right = st.columns(2, gap="large")
    with left:
        section_title("Hit Rate@K")
        chart = CHART_DIR / "eval_hit_rate_by_k.png"
        with card():
            if chart.exists():
                st.image(str(chart))
            else:
                st.caption("Chart not found.")
    with right:
        section_title("Evaluation Summary")
        html_table(summary.assign(Mean=lambda d: d["Mean"].map(lambda v: f"{v:,.3f}"), Std=lambda d: d["Std"].map(lambda v: f"{v:,.3f}")),
                   height=420, num_cols=("Mean", "Std"))

    left, right = st.columns(2, gap="large")
    with left:
        section_title("Rule Statistics")
        stats = read_csv("evaluation_rule_stats.csv")
        if stats is None:
            missing("evaluation_rule_stats.csv", "Anne")
        else:
            stats = stats.rename(columns={stats.columns[0]: "Statistic"})
            for col in stats.columns[1:]:
                stats[col] = [f"{v:,.0f}" if name == "count" else f"{v:,.4f}" for name, v in zip(stats["Statistic"], stats[col])]
            html_table(stats, height=320, num_cols=tuple(stats.columns[1:]))
    with right:
        section_title("Top Rules by Lift")
        top = read_csv("evaluation_top_rules.csv")
        if top is None:
            missing("evaluation_top_rules.csv", "Anne")
        else:
            html_table(top, height=320, num_cols=("support", "confidence", "lift"),
                       fmt={c: (lambda v: f"{v:,.3f}") for c in ("support", "confidence", "lift")})

    g1, g2 = st.columns(2, gap="large")
    for column, name, title in ((g1, "eval_rules_scatter.png", "Support vs Confidence"),
                                (g2, "eval_rule_distributions.png", "Rule Distributions")):
        with column:
            section_title(title)
            with card():
                if (CHART_DIR / name).exists():
                    st.image(str(CHART_DIR / name))
                else:
                    st.caption("Chart not found.")

    section_title("Results and Discussion")
    report = DOCS_DIR / "evaluation_report.md"
    if report.exists():
        text = report.read_text(encoding="utf-8")
        with card():
            st.markdown(text)
        st.download_button("Download the report (Markdown)", text, "evaluation_report.md", "text/markdown")
    else:
        empty_state("Report not found", "Run <code>python 06_evaluation.py</code> to create <code>docs/evaluation_report.md</code>.")


{"Overview": page_overview, "Charts": page_charts, "Frequent Itemsets": page_itemsets,
 "Association Rules": page_rules, "Recommender": page_recommender, "Evaluation": page_evaluation}[page]()