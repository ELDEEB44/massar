INK = "#15171C"
TEXT = "#15171C"
PENCIL = "#555A66"
RULE = "#D5D3CB"
PAPER = "#F2F1ED"
CARD = "#FCFCFA"
GOOD = "#0B7A5A"
MID = "#B07A00"
WEAK = "#B93A0A"

TANGERINE = "#FF5A1F"
SAFFRON = "#FFB400"
VIOLET = "#6B4EFF"
JADE = "#12A07A"
TEAL = "#4CC3D6"

CRITERION_COLORS = {
    "technical": "#6B4EFF",
    "relevance": "#12A07A",
    "depth": "#E0A000",
    "problem_solving": "#F2560F",
    "communication": "#D0306B",
    "completeness": "#0E8FA3",
}


def _rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _lum(rgb: tuple[float, float, float]) -> float:
    f = lambda v: v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (f(v) for v in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(fg: str, bg: str) -> float:
    a, b = _lum(_rgb(fg)), _lum(_rgb(bg))
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def mix(fg: str, bg: str, alpha: float) -> str:
    return "#" + "".join(f"{round(255 * (x * alpha + y * (1 - alpha))):02X}" for x, y in zip(_rgb(fg), _rgb(bg)))


def on_colour(bg: str) -> str:
    return "#FFFFFF" if contrast("#FFFFFF", bg) > contrast(INK, bg) else INK


def readable(fg: str, bg: str = CARD, minimum: float = 4.5) -> str:
    if contrast(fg, bg) >= minimum:
        return fg
    dark_bg = _lum(_rgb(bg)) < 0.18
    r, g, b = _rgb(fg)
    for step in range(1, 41):
        k = step / 40
        t = (r + (1 - r) * k, g + (1 - g) * k, b + (1 - b) * k) if dark_bg else (r * (1 - k), g * (1 - k), b * (1 - k))
        cand = "#" + "".join(f"{round(255 * v):02X}" for v in t)
        if contrast(cand, bg) >= minimum:
            return cand
    return "#FFFFFF" if dark_bg else INK


FAMILIES = {
    "data": ("Data analytics", "تحليل البيانات", SAFFRON, INK),
    "ml": ("ML and AI", "التعلّم الآلي والذكاء الاصطناعي", VIOLET, "#FFFFFF"),
    "software": ("Software", "هندسة البرمجيات", JADE, INK),
    "business": ("Business", "الأعمال", TEAL, INK),
}
ROLE_FAMILY = {
    "Data Analyst": "data", "Data Scientist": "data",
    "AI Engineer": "ml", "Machine Learning Engineer": "ml",
    "Software Engineer": "software", "Backend Developer": "software", "Frontend Developer": "software",
    "Business Analyst": "business",
}

RADIUS = {"sm": 10, "md": 14, "lg": 18, "xl": 24}
SHADOW = f"4px 4px 0 {INK}"
SPACE = {"xs": 4, "sm": 8, "md": 12, "lg": 20, "xl": 32}

THEME_CSS = f"""
:root {{
  --masaar-ink: {INK}; --masaar-text: {TEXT}; --masaar-pencil: {PENCIL}; --masaar-rule: {RULE}; --masaar-paper: {PAPER};
  --masaar-good: {GOOD}; --masaar-mid: {MID}; --masaar-weak: {WEAK};
  --card: {CARD}; --tangerine: {TANGERINE}; --saffron: {SAFFRON}; --violet: {VIOLET}; --jade: {JADE}; --teal: {TEAL};
  --hard: {SHADOW};
}}

.stButton > button, .stDownloadButton > button {{
  color: var(--ink) !important; background: var(--card) !important; border: 1.5px solid var(--ink) !important;
  border-radius: 12px !important; font-weight: 700 !important; min-height: 44px; box-shadow: none !important;
  transition: transform .08s ease, box-shadow .08s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
  background: #FFFFFF !important; color: var(--ink) !important; transform: translate(-1px, -1px); box-shadow: 3px 3px 0 var(--ink) !important;
}}
.stButton > button:active {{ transform: translate(1px, 1px); box-shadow: none !important; }}
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] {{ color: {INK} !important; font-weight: 700; font-size: .86rem; }}
.stButton > button:disabled {{ opacity: .6; box-shadow: none !important; transform: none; }}
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {{
  background: var(--ink) !important; color: #F2F1ED !important; border-color: var(--ink) !important;
}}
.stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {{
  background: var(--ink) !important; color: #FFFFFF !important; box-shadow: 3px 3px 0 var(--tangerine) !important;
}}
.stButton > button p, .stDownloadButton > button p {{ color: inherit !important; }}
.stTextInput input, .stNumberInput input, .stSelectbox [data-baseweb="select"] > div, .stMultiSelect [data-baseweb="select"] > div {{
  background: #FFFFFF !important; color: var(--ink) !important; border: 1.5px solid #8A8E98 !important; border-radius: 12px !important;
}}
.stTextArea textarea {{ border: 1.5px solid #8A8E98 !important; border-radius: 12px !important; }}
.stTextArea textarea:focus, .stTextInput input:focus {{ border-color: var(--ink) !important; box-shadow: 3px 3px 0 var(--ink) !important; }}
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p {{ color: var(--ink); font-weight: 600; }}
[data-testid="stExpander"] details {{ background: var(--card) !important; border: 1.5px solid var(--rule) !important; border-radius: 14px !important; box-shadow: none !important; }}
[data-testid="stExpander"] details[open] {{ border-color: var(--ink) !important; }}
[data-testid="stExpander"] summary {{ min-height: 44px; }}
[data-testid="stExpander"] {{ margin: .5rem 0; }}
[data-testid="stExpander"] summary p {{ font-weight: 700; color: var(--ink); }}

.st-key-lang_btn .stButton > button {{ background: transparent !important; color: #FFFFFF !important; border: 1.5px solid rgba(255,255,255,.55) !important; min-height: 38px; }}
.st-key-lang_btn .stButton > button:hover {{ background: rgba(255,255,255,.14) !important; color: #FFFFFF !important; box-shadow: none !important; transform: none; }}
.st-key-lang_btn .stButton > button p {{ color: #FFFFFF !important; }}

.masaar-frame {{ color: var(--ink); background: var(--card); border: 1.5px solid var(--ink); border-radius: {RADIUS["lg"]}px; box-shadow: var(--hard); overflow: hidden; margin-bottom: 18px; }}
.masaar-frame-accent {{ height: 6px; }}
.masaar-frame-header {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 14px 18px 10px; border-bottom: 1.5px solid var(--rule); }}
.masaar-frame-title {{ color: var(--ink); font-family: var(--serif); font-weight: 700; font-size: 1.1rem; }}
.masaar-frame-body {{ padding: 16px 18px 18px; }}
.masaar-chip {{ display: inline-flex; align-items: center; border-radius: 999px; padding: 5px 11px; font-size: .78rem; font-weight: 700; }}
.concept-cloud, .topic-cloud {{ display: flex; flex-wrap: wrap; gap: 10px; }}
.concept-chip, .topic-chip {{
  display: inline-flex; align-items: center; min-height: 36px; padding: 7px 13px; border-radius: 999px; color: var(--ink);
  background: var(--chip, #FFB400); font-weight: 700; border: 1.5px solid var(--ink);
}}
.topic-chip {{ background: #FFFFFF; }}
.recommendation-list {{ list-style: none; padding: 0; margin: 0; display: grid; gap: 10px; }}
.recommendation-list li {{ display: flex; align-items: flex-start; gap: 12px; padding: 13px 15px; border-radius: 14px; background: #FFFFFF; border: 1.5px solid var(--rule); color: var(--ink); line-height: 1.65; }}
.recommendation-number {{ display: inline-grid; place-items: center; flex: 0 0 30px; height: 30px; border-radius: 999px; color: var(--ink); background: var(--saffron); border: 2px solid var(--ink); font-weight: 800; }}
.empty-note {{ color: var(--pencil); }}
.masaar-frame .resource-card {{ background: #FFFFFF; border: 1.5px solid var(--rule); color: var(--ink); }}
.masaar-frame .resource-card h4, .masaar-frame .resource-provider, .masaar-frame .resource-meta, .masaar-frame .fine {{ color: var(--pencil); }}
.masaar-frame .resource-card h4 {{ color: var(--ink); }}
.masaar-frame .resource-link {{ color: var(--ink); text-decoration: underline; text-decoration-color: var(--tangerine); text-decoration-thickness: 3px; }}

.hub-demo {{ display: block; width: fit-content; max-width: 100%; border: 1.5px dashed #8A8E98; border-radius: 14px; padding: 7px 14px; font-size: .84rem; line-height: 1.5; color: #3D424D; margin: 0 0 .6rem; background: rgba(255,255,255,.55); }}
.hub-route {{
  border: 1.5px solid var(--ink); border-radius: 24px; padding: 26px 30px 24px; margin: 1rem 0 1rem; background-color: #FBFAF7;
  background-image: radial-gradient(#CFCDC5 1.2px, transparent 1.4px); background-size: 18px 18px;
}}
.hub-kicker {{ font-size: .8rem; font-weight: 700; letter-spacing: .14em; color: var(--pencil); }}
.hub-route h1.hub-h1 {{ font-family: var(--serif); font-weight: 800; font-size: clamp(1.7rem, 3.2vw, 2.5rem); line-height: 1.15; letter-spacing: -.02em; color: var(--ink); margin: .3rem 0 .4rem; max-width: 24ch; text-wrap: balance; }}
.hub-sub {{ color: #3D424D; font-size: 1rem; line-height: 1.55; max-width: 62ch; margin: 0 0 1.2rem; }}
.hub-rail {{ list-style: none; margin: 0; padding: 0; display: flex; flex-wrap: wrap; gap: 12px 0; }}
.hub-rail li {{ flex: 1 1 170px; min-width: 150px; display: flex; flex-direction: column; gap: 6px; }}
.hub-rail li.loop {{ flex: 0 0 190px; }}
.hub-rail .here {{ height: 24px; display: flex; align-items: flex-end; }}
.hub-rail .here span {{ background: var(--ink); color: #F2F1ED; border-radius: 999px; padding: 2px 12px; font-size: .72rem; font-weight: 700; letter-spacing: .05em; }}
.hub-rail .dl {{ display: flex; align-items: center; min-height: 44px; }}
.hub-rail .dot {{
  flex: 0 0 auto; width: 34px; height: 34px; box-sizing: border-box; border-radius: 999px; border: 3px solid var(--ink); display: flex; align-items: center; justify-content: center;
  font-family: var(--serif); font-weight: 800; font-size: 1rem; background: var(--card); color: var(--ink);
}}
.hub-rail li.done .dot {{ background: var(--ink); color: #F2F1ED; }}
.hub-rail li.cur .dot {{ width: 42px; height: 42px; background: var(--tangerine); }}
.hub-rail .ln {{ flex: 1; margin: 0 10px; height: 0; border-top: 4px dashed var(--ink); }}
.hub-rail li.done .ln {{ border-top-style: solid; }}
.hub-rail .lbl {{ font-family: var(--serif); font-weight: 700; font-size: 1.02rem; color: var(--ink); }}
.hub-rail .cap {{ font-size: .86rem; color: #3D424D; }}
.hub-rail .reloop {{ display: inline-flex; align-items: center; gap: 8px; border: 2px dashed var(--ink); border-radius: 999px; padding: 6px 14px; font-weight: 600; font-size: .82rem; background: transparent; color: var(--ink); }}

.hub-profile {{ background: var(--card); border: 1.5px solid var(--rule); border-radius: 18px; padding: 14px 18px; display: flex; flex-wrap: wrap; align-items: center; gap: 8px 10px; margin-bottom: .2rem; }}
.st-key-hub_editor {{ background: var(--card); border: 1.5px solid var(--ink); border-radius: 18px; padding: 16px 20px 8px; margin: .4rem 0 .8rem; }}
.hub-profile b.t {{ font-family: var(--serif); font-size: 1rem; margin-inline-end: 4px; }}
.hub-lvl {{ background: var(--saffron); border-radius: 999px; padding: 5px 14px; font-weight: 700; font-size: .86rem; }}
.hub-skill {{ display: inline-flex; align-items: center; gap: 6px; background: var(--paper); border: 1.5px solid var(--rule); border-radius: 999px; padding: 5px 12px; font-size: .86rem; }}
.hub-skill small {{ color: var(--pencil); font-size: .74rem; }}
.hub-skill.ok {{ border-color: var(--jade); }}
.hub-skill.more {{ border-style: dashed; border-color: #8A8E98; }}

.st-key-hub_filter [role="radiogroup"] {{ gap: 8px; flex-wrap: wrap; }}
.st-key-hub_filter label:is([data-baseweb="radio"],[data-testid="stRadioOption"]) {{ border: 1.5px solid var(--ink); border-radius: 999px; padding: 0 16px; min-height: 44px; display: flex; align-items: center; background: #FFFFFF; margin: 0; cursor: pointer; }}
.st-key-hub_filter label:is([data-baseweb="radio"],[data-testid="stRadioOption"]) > div:first-child {{ display: none; }}
.st-key-hub_filter label[data-testid="stRadioOption"] > div > div:first-child:not([data-testid="stMarkdownContainer"]) {{ display: none; }}
.st-key-hub_filter label:is([data-baseweb="radio"],[data-testid="stRadioOption"]) p {{ font-weight: 700; font-size: .9rem; color: var(--ink); }}
.st-key-hub_filter label:is([data-baseweb="radio"],[data-testid="stRadioOption"]):hover {{ box-shadow: 2px 2px 0 var(--ink); }}
.st-key-hub_filter label:is([data-baseweb="radio"],[data-testid="stRadioOption"]):has(input:checked) {{ background: var(--ink); }}
.st-key-hub_filter label:is([data-baseweb="radio"],[data-testid="stRadioOption"]):has(input:checked) p {{ color: #F2F1ED; }}
.st-key-hub_filter label:is([data-baseweb="radio"],[data-testid="stRadioOption"]):has(input:focus-visible) {{ outline: 3px solid var(--tangerine); outline-offset: 2px; }}

.hub-legend {{ display: flex; flex-wrap: wrap; gap: 4px 16px; font-size: .84rem; color: #3D424D; margin: .2rem 0 .8rem; }}
.hub-legend i {{ display: inline-block; width: 14px; height: 14px; border-radius: 999px; border: 1.5px solid var(--ink); margin-inline-end: 6px; vertical-align: -2px; }}
.st-key-hub_list {{ position: relative; display: flex; flex-direction: column; gap: 14px; }}
.st-key-hub_list::before {{ content: ""; position: absolute; inset-inline-start: 21px; top: 24px; bottom: 24px; width: 4px; border-radius: 2px; background: var(--ink); }}
div[class*="st-key-hub_row_"] {{ position: relative; }}
div[class*="st-key-hub_row_"] [data-testid="stElementContainer"]:has(button) {{ position: absolute; inset: 0; z-index: 3; margin: 0; }}
div[class*="st-key-hub_row_"] [data-testid="stElementContainer"]:has(button) button {{ width: 100%; height: 100%; opacity: 0; cursor: pointer; }}
.hub-row {{ position: relative; display: flex; gap: 12px; align-items: flex-start; }}
.hub-row .rdot {{ position: relative; z-index: 1; flex: 0 0 46px; width: 46px; height: 46px; box-sizing: border-box; border-radius: 999px; border: 3px solid var(--ink); display: flex; align-items: center; justify-content: center; font-family: var(--serif); font-weight: 800; font-size: 1.15rem; }}
.hub-row .rcard {{ flex: 1; min-width: 0; background: #FFFFFF; border: 1.5px solid var(--rule); border-radius: 18px; padding: 12px 16px; transition: box-shadow .08s ease, transform .08s ease, border-color .08s ease; }}
div[class*="st-key-hub_row_"]:hover .rcard {{ border-color: var(--ink); }}
div[class*="st-key-hub_row_"]:has(button:focus-visible) .rcard {{ outline: 3px solid var(--tangerine); outline-offset: 2px; }}
.hub-row.sel .rcard {{ border: 2px solid var(--ink); box-shadow: var(--hard); }}
.hub-row .rtop {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; }}
.hub-row .rt {{ font-family: var(--serif); font-weight: 700; font-size: 1.2rem; line-height: 1.25; color: var(--ink); }}
.hub-row .rm {{ font-size: .86rem; color: #3D424D; }}
.hub-row .rs {{ flex: 0 0 auto; text-align: end; line-height: 1; white-space: nowrap; }}
.hub-row .rs b {{ font-family: var(--serif); font-weight: 800; font-size: 1.9rem; color: var(--ink); }}
.hub-row .rs em {{ font-style: normal; font-weight: 700; font-size: .85rem; }}
.hub-row .rs small {{ display: block; font-size: .72rem; color: var(--pencil); margin-top: 2px; }}
.rtags {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; align-items: center; }}
.pill {{ display: inline-flex; align-items: center; gap: 4px; border-radius: 999px; padding: 2px 10px; font-size: .78rem; font-weight: 700; }}
.pill.step {{ background: #FFE6DC; color: #9A3208; }}
.pill.fit {{ background: #DDF3EA; color: #0B6B4E; }}
.pill.have {{ background: #DDF3EA; color: #0B6B4E; font-weight: 600; }}
.pill.gap {{ background: #FFE6DC; color: #9A3208; font-weight: 600; border: 1.5px dashed #E8825A; padding: 1px 9px; }}
.pill.up {{ background: #DDF3EA; color: #0B6B4E; }}
.pill.down {{ background: #FFE6DC; color: #9A3208; }}
.pill.same {{ background: #ECEBE6; color: #3D424D; }}
.pill.new {{ background: var(--saffron); color: var(--ink); }}

.st-key-hub_detail {{ background: #FFFFFF; border: 2px solid var(--ink); border-radius: 22px; padding: 22px 22px 16px; box-shadow: 6px 6px 0 var(--ink); }}
.hub-detail .dh {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; }}
.hub-detail .fam {{ border-radius: 999px; padding: 3px 14px; font-size: .8rem; font-weight: 700; }}
.hub-detail .rk {{ font-size: .76rem; font-weight: 700; color: var(--pencil); letter-spacing: .08em; }}
.hub-detail h2 {{ font-family: var(--serif); font-weight: 800; font-size: 1.85rem; line-height: 1.15; letter-spacing: -.01em; margin: 0; color: var(--ink); }}
.hub-detail .dm {{ color: #3D424D; font-size: .95rem; margin-bottom: 14px; }}
.hub-detail h3 {{ font-family: var(--serif); font-weight: 700; font-size: 1rem; margin: 0 0 8px; color: var(--ink); }}
.hub-why {{ list-style: none; padding: 0; margin: 0 0 12px; display: flex; flex-direction: column; gap: 8px; font-size: .95rem; }}
.hub-why li {{ display: flex; gap: 10px; align-items: flex-start; }}
.hub-why .mk {{ flex: 0 0 22px; height: 22px; border-radius: 999px; display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: .85rem; color: var(--ink); margin-top: 1px; }}
.hub-cta-note {{ font-size: .82rem; color: var(--pencil); margin: 6px 0 4px; }}
.st-key-hub_detail .stButton > button[kind="primary"], .st-key-hub_detail [data-testid="stBaseButton-primary"] {{ min-height: 56px; border-radius: 16px !important; font-size: 1.05rem; }}

.hub-sec {{ font-family: var(--serif); font-weight: 800; font-size: 1.6rem; letter-spacing: -.01em; color: var(--ink); margin: 1.4rem 0 .1rem; }}
.hub-sec-note {{ color: #3D424D; font-size: .95rem; margin: 0 0 .9rem; max-width: 70ch; }}
div[class*="st-key-hub_gap_"] {{ background: #FFFFFF; border: 1.5px solid var(--ink); border-radius: 20px; padding: 18px 18px 12px; }}
div[class*="st-key-hub_gap_"] [data-testid="stBaseButton-secondary"], div[class*="st-key-hub_gap_"] .stButton > button {{ background: var(--tangerine) !important; border: 2px solid var(--ink) !important; width: 100%; }}
.hub-gap .gn {{ font-family: var(--serif); font-weight: 800; font-size: 1.5rem; line-height: 1.2; color: var(--ink); }}
.hub-dots {{ display: flex; gap: 5px; margin: 8px 0; direction: ltr; }}
.hub-dots i {{ flex: 1; max-width: 22px; aspect-ratio: 1; border-radius: 999px; box-sizing: border-box; border: 2px solid var(--ink); background: #FFFFFF; }}
.hub-dots i.on {{ background: var(--tangerine); }}
.hub-dots i.bar {{ box-shadow: 0 0 0 2.5px var(--saffron); }}
.st-key-hub_pending {{ background: #FFF1C2; border: 2px solid var(--ink); border-radius: 18px; padding: 16px 20px; box-shadow: var(--hard); margin: .4rem 0 1rem; }}
.hub-pending-t {{ font-weight: 700; margin-bottom: .6rem; }}
.hub-gap .gnote {{ font-size: .88rem; color: #3D424D; margin-bottom: 8px; }}

.hub-card {{ background: #FFFFFF; border: 1.5px solid var(--ink); border-radius: 22px; padding: 20px 22px; margin-bottom: 14px; }}
.hub-card h3 {{ font-family: var(--serif); font-weight: 800; font-size: 1.3rem; margin: 0 0 12px; color: var(--ink); }}
.dumb {{ margin-bottom: 14px; }}
.dumb .dtop {{ display: flex; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 4px; }}
.dumb .dtop b {{ font-family: var(--serif); font-size: 1.05rem; }}
.dumb .dtop span {{ font-size: .86rem; font-weight: 700; }}
.dumb .track {{ position: relative; height: 28px; margin: 0 10px; direction: ltr; }}
.dumb .track .base {{ position: absolute; left: 0; right: 0; top: 12px; height: 4px; border-radius: 2px; background: #E4E2DA; }}
.dumb .track .seg {{ position: absolute; top: 11px; height: 6px; border-radius: 3px; background: var(--ink); }}
.dumb .track .seg.up {{ background: var(--jade); }}
.dumb .track .seg.down {{ background: var(--tangerine); }}
.dumb .track .seg.same {{ background: var(--saffron); }}
.dumb .track .c {{ position: absolute; top: 5px; width: 18px; height: 18px; margin-left: -9px; box-sizing: border-box; border-radius: 999px; border: 3px solid var(--ink); background: #FFFFFF; }}
.dumb .track .m {{ position: absolute; top: 3px; width: 22px; height: 22px; margin-left: -11px; box-sizing: border-box; border-radius: 999px; border: 3px solid var(--ink); background: var(--ink); }}
.dumb-legend {{ display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: .82rem; color: #3D424D; border-top: 1.5px solid #E4E2DA; padding-top: 10px; }}
.dumb-legend i {{ display: inline-block; width: 15px; height: 15px; border-radius: 999px; border: 3px solid var(--ink); box-sizing: border-box; vertical-align: -3px; margin-inline-end: 6px; }}
.hub-move {{ display: flex; align-items: center; gap: 10px; padding: 8px 0; border-top: 1.5px solid #E4E2DA; }}
.hub-move:first-of-type {{ border-top: 0; }}
.hub-move .mn {{ flex: 0 0 38px; height: 38px; border-radius: 999px; border: 3px solid var(--ink); display: flex; align-items: center; justify-content: center; font-family: var(--serif); font-weight: 800; }}
.hub-move .mt {{ flex: 1; min-width: 0; }}
.hub-move .mt b {{ font-family: var(--serif); font-size: 1.02rem; display: block; line-height: 1.25; }}
.hub-move .mt span {{ font-size: .82rem; color: #3D424D; }}
.st-key-hub_next {{ background: var(--ink); border-radius: 24px; padding: 20px 22px 18px; }}
.hub-next {{ color: #F2F1ED; }}
.hub-move .mt .pr {{ font-style: normal; font-weight: 700; color: var(--ink); }}
.hub-next .kick {{ display: inline-block; background: var(--saffron); color: var(--ink); border-radius: 999px; padding: 2px 14px; font-size: .8rem; font-weight: 700; }}
.hub-next .big {{ font-family: var(--serif); font-weight: 800; font-size: 2rem; line-height: 1.1; margin: 8px 0 4px; color: #FFFFFF; }}
.hub-next p {{ color: #E4E5EA; margin: 0 0 10px; }}
.st-key-hub_next .stButton > button[kind="primary"] {{ background: var(--tangerine) !important; color: var(--ink) !important; border: 2px solid var(--tangerine) !important; }}
.st-key-hub_next .stButton > button[kind="secondary"] {{ background: transparent !important; color: #F2F1ED !important; border-color: #8A8E98 !important; }}
.st-key-hub_next .stButton > button[kind="secondary"] p {{ color: #F2F1ED !important; }}

@media (max-width: 900px) {{
  .st-key-hub_cols [data-testid="stHorizontalBlock"] {{ flex-direction: column-reverse; gap: 1.2rem; }}
  .st-key-hub_cols [data-testid="stColumn"] {{ width: 100% !important; flex: 1 1 100% !important; min-width: 0 !important; }}
  .st-key-hub_detail [data-testid="stHorizontalBlock"] {{ flex-direction: row !important; flex-wrap: nowrap !important; gap: .6rem; }}
  .st-key-hub_detail [data-testid="stColumn"] {{ flex: 1 1 0 !important; min-width: 0 !important; width: auto !important; }}
  .st-key-hub_gaps [data-testid="stHorizontalBlock"] {{ flex-direction: column; }}
  .st-key-hub_gaps [data-testid="stColumn"] {{ width: 100% !important; flex: 1 1 100% !important; }}
}}
@media (max-width: 640px) {{
  .block-container {{ padding: .75rem .75rem 4rem !important; }}
  .masaar-frame-header {{ padding: 12px 14px 8px; }}
  .masaar-frame-body {{ padding: 12px 14px 14px; }}
  .hub-route {{ padding: 18px 16px 16px; border-radius: 20px; }}
  .hub-route h1.hub-h1 {{ font-size: 1.65rem; }}
  .hub-sub {{ font-size: .94rem; }}
  .hub-rail {{ flex-wrap: nowrap; gap: 0; }}
  .hub-rail li {{ flex: 1 1 0; min-width: 0; }}
  .hub-rail li.loop, .hub-rail .cap {{ display: none; }}
  .hub-rail .lbl {{ font-size: .8rem; line-height: 1.2; }}
  .hub-rail .dot {{ width: 28px; height: 28px; font-size: .88rem; border-width: 2.5px; }}
  .hub-rail li.cur .dot {{ width: 34px; height: 34px; }}
  .hub-rail .ln {{ margin: 0 5px; border-top-width: 3px; }}
  .hub-rail li:last-of-type .here, .hub-rail li:nth-child(4) .here {{ justify-content: flex-end; }}
  .hub-rail .here span {{ font-size: .62rem; padding: 2px 8px; white-space: nowrap; }}
  .hub-row .rt {{ font-size: 1.05rem; }}
  .hub-row .rs b {{ font-size: 1.6rem; }}
  .st-key-hub_detail {{ padding: 18px 16px 12px; box-shadow: 4px 4px 0 var(--ink); }}
}}
@media (prefers-reduced-motion: reduce) {{ .stButton > button, .hub-row .rcard {{ transition: none !important; }} }}
"""


def frame_html(title: str, body: str, accent: str = INK, chip: str = "") -> str:
    chip_html = f'<span class="masaar-chip" style="background:{accent}22;color:{INK}">{chip}</span>' if chip else ""
    return (
        '<section class="masaar-frame">'
        f'<div class="masaar-frame-accent" style="background:{accent}"></div>'
        f'<header class="masaar-frame-header"><span class="masaar-frame-title">{title}</span>{chip_html}</header>'
        f'<div class="masaar-frame-body">{body}</div></section>'
    )
