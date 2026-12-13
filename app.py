from __future__ import annotations

import html
import json
import os
import re
import time
from collections import defaultdict
from statistics import mean

import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import torch

from masaar.engine import interview
from masaar.engine.adaptive import candidate_logits, decide, self_consistent
from masaar.engine.evaluator import CRITERION_LABEL, RUBRIC, WEIGHTS, evaluate
from masaar.engine.prompts import build_question_prompt
from masaar.engine.providers import get_provider
from masaar.engine.report import build_report
from masaar.engine.toolkit import load_toolkit
from masaar.i18n import CRITERION_AR, DIFF_AR, EXPERT_AR, KIND_AR, LEVEL_AR, QUESTION_AR, ROLE_AR, TOPIC_AR
from masaar.nn.decoding import beam_search, filtered_probs, sample
from masaar.nn.inference import TinyCausalLM, generate, kv_cache_bytes, linear_weight_bytes, magnitude_prune, quantize_int8, sparsity
from masaar.nn.lm import next_logits_fn
from masaar.nn.word2vec import words as w2v_words
from masaar.nn.moe import EXPERT_NAMES, FEATURES, expert_utilization, load_balancing_loss
from masaar.nn.transformer import pad_batch
from masaar.question_bank import BANK, BY_ID, KINDS, LEVELS, ROLES, TOPIC_LABELS, candidates
from masaar.store import Store
from masaar.ui_text import STAGES, STR
from masaar.voice import stt_backend, transcribe
from masaar import fx
from masaar.theme import CARD, CRITERION_COLORS, PAPER, THEME_CSS, frame_html, mix, on_colour, readable
from masaar.engine.study_plan import build_study_mission
from masaar.resources import load_resources, match_resources
from masaar import career_ui

st.set_page_config(page_title="Masaar · مسار", page_icon="assets/favicon-32.png", layout="wide", initial_sidebar_state="collapsed")

INK, TEXT, PENCIL, RULE = "#15171C", "#15171C", "#555A66", "#D5D3CB"
GOOD, MID, WEAK = "#0B7A5A", "#15171C", "#B93A0A"
CRIT_COLOR = {"technical": "#6B4EFF", "relevance": "#12A07A", "depth": "#E0A000",
              "problem_solving": "#F2560F", "communication": "#D0306B", "completeness": "#0E8FA3"}
EXPERT_COLOR = {"Technical knowledge": "#6B4EFF", "Communication": "#D0306B", "Problem solving": "#F2560F", "Answer relevance": "#12A07A"}
HIGHLIGHT = {"name": "#FFB400", "role": "#7FDCC0", "kind": "#8FD9E6", "diff": "#FFA37F", "n": "#B7A9FF", "level": "#7FDCC0"}
STAGE_COLOR = ["#6B4EFF", "#12A07A", "#E0A000", "#0E8FA3", "#6B4EFF", "#F2560F", "#D0306B", "#E0A000", "#12A07A", "#0E8FA3", "#D0306B"]
DIFFICULTIES = ["Adaptive", "Easy", "Medium", "Hard"]

ss = st.session_state
ss.setdefault("lang", "en")
AR = ss.lang == "ar"


def t(key: str, **kw) -> str:
    s = STR[key][1 if AR else 0]
    return s.format(**kw) if kw else s


def lbl(value: str, table: dict) -> str:
    return table.get(value, value) if AR else value


def crit_label(c: str) -> str:
    return CRITERION_AR[c] if AR else CRITERION_LABEL[c]


def expert_label(e: str) -> str:
    return EXPERT_AR[e] if AR else e


def topic_label(tp: str) -> str:
    return TOPIC_AR.get(tp, tp) if AR else TOPIC_LABELS.get(tp, tp)


LOGO = """<svg width="{s}" height="{s}" viewBox="0 0 48 48" aria-label="Masaar logo" role="img">
<rect x="1.5" y="1.5" width="45" height="45" rx="13" fill="#15171C" stroke="#F2F1ED" stroke-width="2"/>
<path d="M10 34 C 17 34, 17 24, 24 24 S 31 14, 38 14" stroke="#F2F1ED" stroke-width="3" fill="none" stroke-linecap="round" stroke-dasharray="1 5.5"/>
<circle cx="10" cy="34" r="4" fill="#12A07A" stroke="#F2F1ED" stroke-width="1.6"/><circle cx="24" cy="24" r="4" fill="#6B4EFF" stroke="#F2F1ED" stroke-width="1.6"/>
<circle cx="38" cy="14" r="5.4" fill="#FF5A1F" stroke="#F2F1ED" stroke-width="2"/>
</svg>"""


def logo(size: int = 40) -> str:
    return LOGO.format(s=size)


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=Instrument+Sans:wght@400;500;600;700&family=Cairo:wght@400;500;600;700;800&display=swap');
:root{--paper:#F2F1ED;--ink:#15171C;--text:#15171C;--pencil:#555A66;--rule:#D5D3CB;--good:#0B7A5A;--weak:#B93A0A;
  --sans:'Instrument Sans','Cairo',system-ui,sans-serif;--serif:'Bricolage Grotesque','Cairo','Instrument Sans',system-ui,sans-serif;--card:#FCFCFA;--tangerine:#FF5A1F;--saffron:#FFB400;--violet:#6B4EFF;--jade:#12A07A;--teal:#4CC3D6;}
html,body,.stApp,.stMarkdown,p,li,label,input,textarea,button,[data-testid="stWidgetLabel"]{font-family:var(--sans);}
.stApp{color:var(--text);background:radial-gradient(#CFCDC5 1.1px, transparent 1.4px) 0 0/22px 22px,#F2F1ED;background-attachment:fixed;}
header[data-testid="stHeader"],[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],#MainMenu,footer{display:none!important;}
.block-container{max-width:1160px;padding:1.1rem 2rem 5rem;}
:focus-visible{outline:2px solid var(--ink)!important;outline-offset:2px;}

.st-key-topbar{background:var(--ink);border-radius:20px;padding:14px 22px 20px;position:relative;overflow:hidden;}
.st-key-topbar::after{content:"";position:absolute;left:0;right:0;bottom:0;height:6px;
  background:linear-gradient(90deg,#FF5A1F 0 25%,#FFB400 25% 50%,#6B4EFF 50% 75%,#12A07A 75% 100%);}
.brand{display:flex;align-items:center;gap:12px;}
.brand b{font-family:var(--serif)!important;font-weight:800;font-size:1.6rem;color:#fff;letter-spacing:-.02em;line-height:1;}
.brand .ar{font-family:'Cairo',sans-serif!important;color:#FFB400;font-size:1.3rem;font-weight:700;}
.brand small{display:block;color:#C9CBD2;font-size:.8rem;margin-top:3px;}
.st-key-page [role="radiogroup"]{justify-content:center;gap:26px;}
.st-key-page label:is([data-baseweb="radio"],[data-testid="stRadioOption"]){margin:0;}
.st-key-page label:is([data-baseweb="radio"],[data-testid="stRadioOption"])>div:first-child{display:none;}
.st-key-page label[data-testid="stRadioOption"]>div>div:first-child:not([data-testid="stMarkdownContainer"]){display:none;}
.st-key-page label:is([data-baseweb="radio"],[data-testid="stRadioOption"]) p{font-size:1rem;color:#D8D6CE;padding-bottom:5px;}
.st-key-page label:is([data-baseweb="radio"],[data-testid="stRadioOption"]):hover p{color:#fff;}
.st-key-page label:is([data-baseweb="radio"],[data-testid="stRadioOption"]):has(input:checked) p{color:#fff;font-weight:700;box-shadow:inset 0 -3px 0 #FF5A1F;}
.st-key-page label:is([data-baseweb="radio"],[data-testid="stRadioOption"]):has(input:focus-visible){outline:2px solid #FFB400;outline-offset:4px;border-radius:6px;}
.st-key-lang_btn{display:flex;justify-content:flex-end;}
.st-key-lang_btn button{background:transparent!important;color:#fff!important;border:1px solid rgba(255,255,255,.4)!important;border-radius:999px!important;padding:.3rem 1rem!important;}
.st-key-lang_btn button:hover{background:rgba(255,255,255,.12)!important;}

.brief{font-family:var(--serif)!important;font-weight:800;font-size:clamp(1.8rem,3.3vw,2.6rem);line-height:1.2;color:var(--text);max-width:34ch;margin:2.4rem 0 .9rem;letter-spacing:-.01em;}
mark{color:var(--ink);padding:0 .08em;border-radius:3px;background:linear-gradient(transparent 52%,var(--hl,#FFD166) 52%,var(--hl,#FFD166) 92%,transparent 92%);}
.note{color:var(--pencil);font-size:.96rem;line-height:1.6;max-width:66ch;margin:0 0 1.4rem;}
.fine{color:var(--pencil);font-size:.84rem;line-height:1.55;margin-top:.6rem;}
.st-key-setup,.st-key-margin,.st-key-qcard,.panel,.final,.kv div,.trail,[data-testid="stExpander"] details{
  background:#FCFCFA!important;border:1.5px solid var(--ink)!important;box-shadow:none;}
.st-key-setup{border-radius:20px;padding:22px 24px 14px;margin-top:14px;box-shadow:4px 4px 0 var(--ink);}
.st-key-hero{border-radius:24px;padding:30px 34px 26px;margin-top:18px;position:relative;overflow:hidden;background-color:#15171C;
  background-image:radial-gradient(rgba(255,255,255,.14) 1.2px,transparent 1.5px);background-size:20px 20px;}
.st-key-hero::after{content:"";position:absolute;left:0;right:0;bottom:0;height:6px;background:linear-gradient(90deg,#FF5A1F 0 25%,#FFB400 25% 50%,#6B4EFF 50% 75%,#12A07A 75% 100%);}
.st-key-hero .brief{color:#fff;margin:.2rem 0 .8rem;}
.st-key-hero .note{color:#D8D6CE;margin-bottom:1.2rem;}
.st-key-hero mark{color:#15171C;background:var(--hl,#FFB400);padding:0 .22em;border-radius:8px;box-decoration-break:clone;-webkit-box-decoration-break:clone;}
.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;}
.step{display:flex;align-items:center;gap:12px;background:rgba(255,255,255,.08);border:1.5px solid rgba(255,255,255,.28);border-radius:14px;padding:10px 14px;color:#fff;font-size:.92rem;}
.step b{width:30px;height:30px;flex:0 0 30px;border-radius:999px;display:flex;align-items:center;justify-content:center;background:var(--c);color:var(--cn,#15171C);border:2.5px solid #F2F1ED;font-family:var(--serif)!important;font-weight:800;font-size:1.05rem;}
.st-key-qcard{border-radius:20px;padding:20px 24px 12px;border-top:6px solid var(--qc,#FF5A1F)!important;box-shadow:4px 4px 0 var(--ink);}
.ins{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:.6rem 0 .9rem;}
.ins div{border-radius:12px;padding:8px 10px;background:var(--ib);}
.ins b{display:block;font-family:var(--serif)!important;font-size:1.35rem;line-height:1.1;color:var(--if);}
.ins span{font-size:.74rem;color:var(--if);}
.star{display:flex;flex-wrap:wrap;gap:6px;margin:.4rem 0 .2rem;}
.star span{padding:3px 10px;border-radius:999px;font-size:.82rem;font-weight:600;background:var(--sb);color:var(--sf);}
.verdict{display:inline-block;margin-top:.8rem;padding:5px 14px;border-radius:999px;font-weight:700;font-size:.92rem;background:var(--vb);color:var(--vf);}
.answer-hl{line-height:1.75;} .answer-hl mark{--hl:#FFD166;}
.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:600;padding:.5rem 1.2rem;}
.stTextArea textarea{background:#fff repeating-linear-gradient(to bottom,transparent 0,transparent 31px,#E4E2DA 31px,#E4E2DA 32px)!important;
  background-attachment:local!important;line-height:32px!important;font-size:1.02rem!important;padding:0 16px!important;color:var(--text)!important;direction:ltr;text-align:left;}
[data-testid="stExpander"] details{border:1px solid var(--rule);border-radius:12px;background:#fff;}
[data-testid="stExpander"] summary p{font-size:.98rem;}

.progress{display:flex;gap:6px;margin:1.8rem 0 .5rem;}
.seg{flex:1;border-top:5px solid var(--rule);border-radius:3px;padding-top:6px;font-size:.8rem;color:var(--pencil);font-variant-numeric:tabular-nums;}
.seg.done{border-color:var(--c);color:var(--text);} .seg.now{border-color:#FF5A1F;color:var(--ink);font-weight:700;}
.context{color:var(--pencil);font-size:.94rem;margin:0 0 1.8rem;}
.q-label{display:inline-block;font-size:.86rem;margin:0 0 .6rem;padding:3px 10px;border-radius:999px;background:var(--qbg,#ECEBE6);color:var(--qfg,#15171C);font-weight:600;}
.question{font-family:var(--serif)!important;font-weight:700;font-size:clamp(1.55rem,2.6vw,2.15rem);line-height:1.26;color:var(--text);max-width:34ch;margin:0 0 .5rem;}
.question-ar{font-family:'Cairo',sans-serif!important;font-size:1.2rem;line-height:1.7;color:#3D424D;margin:0 0 1rem;direction:rtl;text-align:right;max-width:40ch;}
.st-key-margin{border-radius:20px;padding:20px 22px;}
.m-label{color:var(--pencil);font-size:.88rem;margin:0 0 .3rem;}
.m-score{font-family:var(--serif)!important;font-size:3.6rem;line-height:1;font-weight:800;}
.m-out{color:var(--pencil);font-size:.86rem;margin:.2rem 0 1rem;}
.mark-row{display:grid;grid-template-columns:12px 150px 1fr 38px;align-items:center;gap:10px;font-size:.87rem;margin:9px 0;color:var(--text);}
.sw{width:10px;height:10px;border-radius:3px;display:inline-block;}
.scale{position:relative;height:12px;direction:ltr;}
.scale::before{content:"";position:absolute;left:0;right:0;top:50%;height:4px;transform:translateY(-50%);border-radius:2px;background:var(--track,#EFEEE9);}
.scale.pass::after{content:"";position:absolute;left:75%;top:0;bottom:0;border-left:1px dashed #8A8E98;}
.scale i{position:absolute;top:50%;width:12px;height:12px;border-radius:50%;transform:translate(-50%,-50%);border:2px solid #fff;box-shadow:0 0 0 1px rgba(0,0,0,.08);}
.scale u{position:absolute;left:0;top:50%;height:6px;transform:translateY(-50%);border-radius:3px;text-decoration:none;}
.mark-row b{font-weight:700;text-align:end;font-variant-numeric:tabular-nums;}
.pen{font-size:.9rem;line-height:1.5;margin:.45rem 0;} .pen em{font-style:normal;font-weight:700;}
.decision{font-size:.88rem;color:var(--ink);margin:.9rem 0 0;padding:.55rem .75rem;border-radius:10px;background:#FFF1C2;}
.t-item{padding:13px 0;border-top:1px solid var(--rule);}
.t-q{font-family:var(--serif)!important;font-size:1.02rem;line-height:1.35;color:var(--text);}
.t-a{font-size:.86rem;color:var(--pencil);margin-top:4px;line-height:1.45;}
.t-s{float:right;font-weight:700;margin-left:14px;font-variant-numeric:tabular-nums;}

.report-context{color:var(--pencil);font-size:.95rem;margin:2rem 0 .4rem;}
.final{border-radius:20px;padding:22px 24px;border-top:6px solid var(--fc)!important;box-shadow:4px 4px 0 var(--ink);}
.final-score{font-family:var(--serif)!important;font-size:6.2rem;line-height:.9;font-weight:800;}
.final-out{color:var(--pencil);margin-top:.4rem;}
.final-sum{font-size:1.04rem;line-height:1.65;max-width:46ch;margin-top:1rem;}
.panel{border-radius:18px;padding:20px 22px;margin-bottom:12px;}
.h3{font-family:var(--serif)!important;font-weight:800;font-size:1.4rem;color:var(--text);margin:2rem 0 .7rem;}
ol.plan{padding-inline-start:1.2rem;margin:0;} ol.plan li{margin:.5rem 0;line-height:1.6;max-width:62ch;}
.gaps{font-size:1.02rem;line-height:2.2;} .gaps mark{margin-inline-end:.5rem;}
.trail{font-size:.92rem;line-height:1.5;margin:.35rem 0;padding:.45rem .7rem;border-radius:10px;background:#fff;border:1px solid var(--rule);}
.stats{display:grid;grid-template-columns:repeat(5,1fr);gap:14px;margin:0 0 1.4rem;}
.stat{border-radius:16px;padding:16px 18px;background:var(--bg);}
.stat b{font-family:var(--serif)!important;font-weight:800;font-size:2.6rem;line-height:1;display:block;color:var(--fg);}
.stat span{color:var(--fg);font-size:.9rem;}
.page-title{font-family:var(--serif)!important;font-weight:800;font-size:2.4rem;line-height:1.15;color:var(--text);margin:2rem 0 1rem;}
.detail-label{color:var(--pencil);font-size:.84rem;margin:.9rem 0 .15rem;}
.formula{font-size:.82rem;color:var(--pencil);line-height:1.5;margin:.1rem 0 .5rem;font-variant-numeric:tabular-nums;direction:ltr;text-align:left;}

.stage{display:grid;grid-template-columns:58px 1fr;gap:0 18px;margin:2.6rem 0 .6rem;padding-top:1.4rem;border-top:1px solid var(--rule);}
.stage-n{width:46px;height:46px;border-radius:999px;border:3px solid var(--ink);display:flex;align-items:center;justify-content:center;font-family:var(--serif)!important;font-size:1.5rem;background:var(--sc);color:var(--sn,#15171C);}
.stage-t{font-family:var(--serif)!important;font-size:1.5rem;font-weight:800;line-height:1.2;color:var(--text);}
.stage-l{display:inline-block;font-size:.75rem;font-weight:700;color:var(--sx,var(--sc));background:var(--st);padding:2px 9px;border-radius:999px;margin-inline-start:8px;vertical-align:middle;}
.stage-d{color:var(--pencil);font-size:.94rem;line-height:1.6;max-width:72ch;margin-top:.35rem;}
.tokens{line-height:2.2;font-size:.92rem;direction:ltr;text-align:left;}
.tokens span{display:inline-block;padding:0 6px;margin:0 3px 4px 0;border-radius:5px;line-height:1.7;background:var(--tb);}
.kv{display:flex;gap:16px;flex-wrap:wrap;margin:.6rem 0 1rem;}
.kv div{background:#fff;border:1px solid var(--rule);border-radius:14px;padding:10px 14px;min-width:120px;}
.kv div b{display:block;font-family:var(--serif)!important;font-size:1.8rem;font-weight:800;line-height:1.1;color:var(--ink);}
.kv div span{color:var(--pencil);font-size:.82rem;}
.ltr{direction:ltr;text-align:left;unicode-bidi:isolate;}
.mission-summary{display:flex;gap:12px;align-items:center;flex-wrap:wrap;color:var(--pencil);}
.mission-summary b{font-family:var(--serif)!important;font-size:2rem;color:var(--ink);}
.mission-progress{height:10px;border-radius:999px;background:#fff;border:1.5px solid var(--ink);overflow:hidden;margin-top:12px;}
.mission-progress div{height:100%;border-radius:999px;background:#FF5A1F;}
.mission-reason{color:var(--pencil);font-size:.82rem;margin:4px 0 10px 30px;}
.resource-card{border:1.5px solid var(--rule);border-radius:14px;padding:14px;margin:8px 0;background:#fff;}
.resource-card h4{margin:4px 0 6px;color:var(--ink);font-size:1rem;}
.resource-provider,.resource-meta{color:var(--pencil);font-size:.78rem;}
.resource-link{display:inline-block;margin-top:10px;font-weight:700;color:var(--ink);text-decoration:none;}
.resource-link:hover{text-decoration:underline;}
@media (max-width:760px){.steps{grid-template-columns:1fr;}.ins{grid-template-columns:repeat(2,1fr);}.final-score{font-size:4.8rem;}.stats{grid-template-columns:repeat(2,1fr);}.stage{grid-template-columns:1fr;}
  .st-key-page [role="radiogroup"]{justify-content:flex-start;}}
@media (prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important;}}
</style>
"""

RTL_CSS = """
<style>
.block-container{direction:rtl;}
.block-container .stMarkdown,.block-container p,.block-container li,[data-testid="stWidgetLabel"]{text-align:right;}
.t-s{float:left;margin-left:0;margin-right:14px;}
.brief{max-width:30ch;line-height:1.6;}
.block-container,.stMarkdown,p,li,label,button,.brief,.question-ar,.hub-h1,.hub-row .rt,.hub-detail h2,.hub-sec,.hub-gap .gn{font-family:'Cairo','Instrument Sans',sans-serif!important;}
.hub-row .rs,.hub-row .rdot,.hub-rail .dot,.hub-row .rs b{font-family:'Bricolage Grotesque','Cairo',sans-serif!important;}
.question{direction:ltr;text-align:left;margin-inline-start:auto;}
.stTextArea textarea{direction:ltr;text-align:left;}
</style>
"""


def ui(markup: str) -> None:
    st.markdown(" ".join(line.strip() for line in markup.splitlines() if line.strip()), unsafe_allow_html=True)


ui(CSS)
ui(f"<style>{THEME_CSS}{fx.FX_CSS}</style>")
if AR:
    ui(RTL_CSS)


def esc(v) -> str:
    return html.escape(str(v))


def pen(score: float) -> str:
    return GOOD if score >= 75 else MID if score >= 50 else WEAK


def marks(scores: dict, keys=None, names=None, colors=None, bars=False, scale=100.0) -> str:
    keys = keys or list(WEIGHTS)
    names = names or {k: crit_label(k) for k in keys}
    colors = colors or CRIT_COLOR
    out = []
    for k in keys:
        if k not in scores:
            continue
        v = float(scores[k] or 0)
        pct = max(0.0, min(100.0, 100 * v / scale))
        c = colors.get(k, INK)
        num_c = readable(c) if bars else pen(pct)
        shown = f"{v:.0f}" if scale == 100 else f"{v:.2f}"
        mark = f'<u style="width:{pct:.0f}%;background:{c}"></u>' if bars else f'<i style="left:{pct:.0f}%;background:{pen(pct)}"></i>'
        out.append(f'<div class="mark-row"><span class="sw" style="background:{c}"></span><span>{esc(names.get(k, k))}</span>'
                   f'<div class="scale{"" if bars else " pass"}">{mark}</div><b style="color:{num_c}">{shown}</b></div>')
    return "".join(out)


def plot(fig: go.Figure, key: str, height: int = 260, legend: bool = False) -> None:
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=26 if legend else 10, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Instrument Sans, Cairo, sans-serif", color=PENCIL, size=12), showlegend=legend)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=key)


def speak_button(text: str, started_at: float) -> None:
    safe = json.dumps(text).replace("</", "<\\/")
    markup = f"""
    <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;font-family:'Instrument Sans','Cairo',system-ui,sans-serif">
      <button id="tts" style="all:unset;cursor:pointer;font-weight:600;font-size:14px;color:#fff;background:#6B4EFF;padding:7px 14px;border-radius:999px">🔊 {esc(t('read_aloud'))}</button>
      <span style="font-size:14px;color:#15171C;background:#FFF3C4;padding:6px 12px;border-radius:999px">⏱ <b id="clock">00:00</b> {esc(t('timer'))}</span>
    </div>
    <script>
      const t = {safe}; const start = {started_at * 1000:.0f};
      const pad = n => String(n).padStart(2, '0');
      const tick = () => {{ const s = Math.max(0, Math.floor((Date.now() - start) / 1000));
        document.getElementById('clock').textContent = pad(Math.floor(s / 60)) + ':' + pad(s % 60); }};
      tick(); setInterval(tick, 1000);
      document.getElementById('tts').onclick = () => {{
        if (!('speechSynthesis' in window)) return;
        speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance(t); u.lang = 'en-US'; speechSynthesis.speak(u);
      }};
    </script>"""
    if hasattr(st, "iframe"):
        st.iframe(markup, height=42)
    else:
        components.html(markup, height=42)


def mmss(seconds) -> str:
    if seconds is None:
        return "–"
    seconds = int(seconds)
    return f"{seconds // 60}:{seconds % 60:02d}"


def highlight(text: str, terms: list[str]) -> str:
    out = esc(text)
    terms = [x for x in (terms or []) if x.strip()]
    if not terms:
        return out
    pattern = "|".join(re.escape(esc(x)) for x in sorted(set(terms), key=len, reverse=True))
    return re.sub(f"({pattern})", r"<mark>\1</mark>", out, flags=re.IGNORECASE)


VERDICT_STYLE = {"ready": ("#DDF3EA", "#095A40"), "almost": ("#ECEBE6", "#15171C"), "practise": ("#FFEFD0", "#7A4500"), "basics": ("#FFE6DC", "#9A3208")}


@st.cache_resource(show_spinner="Loading the models…")
def services(db_url: str):
    return load_toolkit(), get_provider(), Store(db_url)


toolkit, provider, store = services(os.getenv("MASAAR_DB_URL", "sqlite:///masaar.db"))
ss.setdefault("iv", None)
ss.setdefault("sid", None)
ss.setdefault("report", None)
ss.setdefault("confirm_exit", False)
ss["s_name"] = ss.get("s_name", "Ahmed")
ss["s_role"] = ss.get("s_role", "Data Analyst")
ss["s_level"] = ss.get("s_level", "Junior")
ss["s_kind"] = ss.get("s_kind", "Technical")
ss["s_diff"] = ss.get("s_diff", "Adaptive")
ss["s_total"] = ss.get("s_total", 5)
ss["s_temp"] = ss.get("s_temp", 0.7)
ss["s_topk"] = ss.get("s_topk", 3)
ss["s_topp"] = ss.get("s_topp", 0.9)
ss["s_votes"] = ss.get("s_votes", 5)
ss["s_preset"] = ss.get("s_preset", "Custom")
ss["page"] = ss.get("page", 3)
career_ui.keep_state(ss)
for _n in range(1, 11):
    ss[f"mode_{_n}"] = ss.get(f"mode_{_n}", "Typing")
    ss[f"answer_{_n}"] = ss.get(f"answer_{_n}", "")
    ss[f"voice_{_n}"] = ss.get(f"voice_{_n}", "")


def toggle_lang():
    ss.lang = "en" if ss.lang == "ar" else "ar"


def render_study_mission(report: dict) -> None:
    mission_key = f"mission_minutes_{ss.sid}"
    daily = st.radio(
        t("mission_minutes"),
        [30, 60, 120],
        index=[30, 60, 120].index(ss.get(mission_key, 60)),
        key=mission_key,
        horizontal=True,
        format_func=lambda n: t("minutes_per_day", n=n),
    )
    mission = store.study_mission(ss.sid)
    if mission is None or mission["daily_minutes"] != int(daily):
        plan = build_study_mission(report, int(daily))
        store.save_study_mission(ss.sid, plan)
        mission = store.study_mission(ss.sid)

    title = t("mission_title_14") if mission["days"] == 14 else t("mission_title")
    chip = f'{mission["progress"]:.0f}%'
    body = (
        f'<div class="mission-summary"><b>{mission["done"]}/{mission["total"]}</b>'
        f'<span>{esc(t("tasks_done"))}</span><span>{esc(t("estimated", h=round(mission["estimated_minutes"] / 60, 1)))}</span></div>'
        '<div class="mission-progress"><div style="width:' + str(mission["progress"]) + '%"></div></div>'
    )
    ui(frame_html(esc(title), body, GOOD, chip))

    for day in mission["plan"]:
        day_body = ""
        for task in day["tasks"]:
            task_id = task["id"]
            checked = task["status"] == "done"
            checkbox = st.checkbox(
                f'{task["title"]} · {task["minutes"]} {t("minutes_short")}',
                value=checked,
                key=f"mission_task_{task_id}",
                help=f'{task["reason"]}. {t("linked_to", area=task["linked_concept"])}',
            )
            new_status = "done" if checkbox else ("pending" if task["status"] == "done" else task["status"])
            if new_status != task["status"]:
                store.set_task_status(task_id, new_status)
                st.rerun()
            day_body += f'<div class="mission-reason">{esc(task["reason"])}</div>'
        ui(frame_html(
            f'{esc(t("day"))} {day["day"]}',
            day_body,
            CRITERION_COLORS.get("communication", "#D0306B"),
            f'{sum(t["minutes"] for t in day["tasks"])} {esc(t("minutes_short"))}',
        ))

    weak_topics = [
        topic for topic, score in sorted((report.get("topic_scores") or {}).items(), key=lambda item: item[1])
        if score < 70
    ]
    resources = load_resources()
    matches = match_resources(resources, weak_topics, report.get("level", "Junior"), "ar" if AR else "en", limit=6)
    if matches:
        cards = ""
        for resource in matches:
            url = str(resource.url)
            verification = t("resource_unverified") if not resource.verified else t("resource_verified")
            cards += (
                '<article class="resource-card">'
                f'<div class="resource-provider">{esc(resource.provider)}</div>'
                f'<h4>{esc(resource.title)}</h4>'
                f'<div class="resource-meta">{esc(resource.format)} · {resource.est_hours:g}h · {esc(resource.language.upper())}</div>'
                f'<span class="masaar-chip" style="background:#DDF3EA;color:#095A40">{esc(t("free"))}</span>'
                f' <span class="fine">{esc(verification)}</span>'
                f'<a class="resource-link" href="{esc(url)}" target="_blank" rel="noopener noreferrer">{esc(t("open_resource"))} ↗</a>'
                '</article>'
            )
        ui(frame_html(t("recommended_resources"), cards, "#6B4EFF", t("free_catalogue")))


with st.container(key="topbar"):
    c1, c2, c3 = st.columns([1.3, 2, 0.8], vertical_alignment="center")
    with c1:
        ui(f'<div class="brand">{logo(42)}<div><b>Masaar</b> <span class="ar">مسار</span><small>{esc(t("tagline"))}</small></div></div>')
    with c2:
        pages = STR["nav"][1 if AR else 0]
        page_idx = st.radio("Page", [3, 0, 1, 2], index=None, format_func=lambda i: pages[i], horizontal=True, label_visibility="collapsed", key="page")
    with c3:
        st.button(t("lang_btn"), key="lang_btn", on_click=toggle_lang)

fx.inject(ss.get("page", 3), ss.get("lang", "en"))


def render_report(report: dict, key: str) -> None:
    if not report or not report.get("question_count"):
        ui(f'<div class="note">{esc(t("no_answers"))}</div>')
        return
    context = t("report_context", role=lbl(report["role"], ROLE_AR), level=lbl(report["level"], LEVEL_AR),
                kind=KIND_AR.get(report["kind"], report["kind"]) if AR else report["kind"].lower())
    ui(f'<div class="report-context">{esc(context)}</div>')
    if report.get("notice"):
        ui(f'<div class="fine">{esc(t("ended_early"))}</div>')
    score = float(report["overall_score"])
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        v = report.get("verdict")
        verdict_html = ""
        if v:
            vb, vf = VERDICT_STYLE.get(v["key"], VERDICT_STYLE["almost"])
            verdict_html = f'<div class="verdict" style="--vb:{vb};--vf:{vf}">{esc(t("verdict"))}: {esc(v["ar"] if AR else v["en"])}</div>'
        path = report.get("difficulty_path") or []
        path_txt = t("then").join((DIFF_AR.get(d, d) if AR else d.lower()) for d in path)
        ui(f"""<div class="final" style="--fc:{pen(score)}"><div class="final-score" style="color:{pen(score)}">{score:.0f}</div>
            <div class="final-out">{esc(t('out_of'))}</div>{verdict_html}<div class="final-sum">{esc(report.get('summary_ar' if AR else 'summary', report['summary']))}</div>
            {f'<div class="fine">⏱ {esc(t("avg_time", t=mmss(report["avg_seconds"])))}</div>' if report.get("avg_seconds") else ''}
            {f'<div class="fine">{esc(t("difficulty_went", p=path_txt))}</div>' if path else ''}</div>""")
    with right:
        ui(f'<div class="panel"><div class="m-label">{esc(t("marks_by"))}</div>{marks(report["criterion_averages"])}</div>')
        panel = report.get("expert_panel", {})
        if panel.get("mean_weights"):
            panel_note = t("panel_note", s="{:.0f}".format(panel["moe_overall"]))
            ui(f'<div class="panel"><div class="m-label">{esc(panel_note)}</div>'
               + marks(panel["mean_weights"], keys=EXPERT_NAMES, names={e: expert_label(e) for e in EXPERT_NAMES}, colors=EXPERT_COLOR, bars=True, scale=1.0)
               + "</div>")
            if panel.get("confidence") is not None:
                confidence = panel["confidence"]
                confidence_label = t("confidence_high") if confidence >= 85 else t("confidence_mid") if confidence >= 70 else t("confidence_low")
                ui(f'<div class="panel"><div class="m-label">{esc(t("score_confidence"))}</div>'
                   f'<div class="m-score" style="color:{GOOD if confidence >= 85 else MID if confidence >= 70 else WEAK}">{confidence:.0f}%</div>'
                   f'<div class="fine">{esc(confidence_label)} · {esc(t("agreement_gap", gap=panel["agreement_gap"]))}</div></div>')

    gaps = report.get("knowledge_gaps") or []
    chips = "".join(
        f'<span class="concept-chip" style="--chip:{["#FFB400", "#7FDCC0", "#B7A9FF", "#FFA37F", "#4CC3D6"][i % 5]}">{esc(g)}</span>'
        for i, g in enumerate(gaps)
    )
    concepts_body = (
        f'<div class="concept-cloud">{chips}</div>'
        if gaps else f'<div class="empty-note">{esc(t("none_missed"))}</div>'
    )
    ui(frame_html(esc(t("missed")), concepts_body, "#FF5A1F", t("concept_count", n=len(gaps))))

    topics = report.get("study_topics_ar" if AR else "study_topics") or []
    if topics:
        topic_chips = "".join(f'<span class="topic-chip">{esc(topic)}</span>' for topic in topics)
        ui(frame_html(
            esc(t("topics_review")),
            f'<div class="topic-cloud">{topic_chips}</div>',
            "#4CC3D6",
            t("topic_count", n=len(topics)),
        ))

    recs = report.get("recommendations_ar" if AR else "recommendations") or report.get("recommendations", [])
    recommendation_items = "".join(
        f'<li><span class="recommendation-number">{i}</span><span>{esc(recommendation)}</span></li>'
        for i, recommendation in enumerate(recs, 1)
    )
    ui(frame_html(
        esc(t("practise")),
        f'<ol class="recommendation-list">{recommendation_items}</ol>',
        "#6B4EFF",
        t("action_count", n=len(recs)),
    ))

    if report.get("decisions"):
        ui(f'<div class="h3">{esc(t("adapted"))}</div>' + "".join(
            f'<div class="trail"><b>{esc(t("question"))} {d["number"]}.</b> {esc(d.get("reason_ar") if AR and d.get("reason_ar") else d["reason"])}</div>'
            for d in report["decisions"]))

    ui(f'<div class="h3">{esc(t("qbyq"))}</div>')
    for q in report.get("per_question", []):
        diff = DIFF_AR.get(q["difficulty"], q["difficulty"]) if AR else q["difficulty"]
        with st.expander(f"{t('question')} {q['number']}  ·  {q['overall']:.0f}/100  ·  {diff}  ·  {topic_label(q['topic'])}"):
            c1, c2 = st.columns([1.2, 1], gap="large")
            with c1:
                ar_q = q.get("question_ar") or ""
                ui(f'<div class="t-q ltr">{esc(q["question"])}</div>' + (f'<div class="question-ar" style="font-size:1rem">{esc(ar_q)}</div>' if AR and ar_q else "")
                   + f'<div class="detail-label">{esc(t("your_answer"))}{" · ⏱ " + mmss(q.get("seconds")) if q.get("seconds") else ""}</div>'
                   + f'<div class="ltr answer-hl">{highlight(q["answer"], q.get("matched_terms"))}</div>'
                   + (f'<div class="fine">{esc(t("terms_note"))}</div>' if q.get("matched_terms") else ""))
                if q.get("evidence"):
                    ui(f'<div class="detail-label">{esc(t("evidence"))}</div><div class="ltr">' + " ".join(f"<mark style='--hl:#BFEBDD'>{esc(e)}</mark>" for e in q["evidence"]) + "</div>")
                ui(f'<div class="detail-label">{esc(t("strong_would"))}</div><div class="note ltr" style="margin:0">{esc(q.get("model_answer", ""))}</div>')
            with c2:
                ui(marks(q))
                strengths = q.get("strengths_ar") if AR and q.get("strengths_ar") is not None else q.get("strengths")
                weaknesses = q.get("weaknesses_ar") if AR and q.get("weaknesses_ar") is not None else q.get("weaknesses")
                for label, items, colour in ((t("worked"), strengths, GOOD), (t("fell_short"), weaknesses, WEAK)):
                    if items:
                        ui(f'<div class="pen" style="color:{colour}"><em>{esc(label)}:</em> {esc("؛ ".join(items) if AR else "; ".join(items))}</div>')
                ui(f'<div class="pen"><em>{esc(t("try"))}:</em> {esc(q.get("improvement_ar") if AR and q.get("improvement_ar") else q.get("improvement", ""))}</div>')
                if q.get("explain"):
                    ui(f'<div class="detail-label">{esc(t("how_calc"))}</div>' + "".join(
                        f'<div class="formula"><b style="color:{readable(CRIT_COLOR[c], PAPER)}">{CRITERION_LABEL[c]} {q[c]:.0f}</b> = {esc(f)}</div>' for c, f in q["explain"].items()))
    if key == str(ss.sid):
        ui(f'<div class="h3">{esc(t("mission_title"))}</div>')
        render_study_mission(report)
    st.download_button(t("download"), data=json.dumps(report, ensure_ascii=False, indent=2, default=str),
                       file_name=f"masaar_report_{key}.json", mime="application/json", key=f"{key}_dl")


def page_setup() -> None:
    name = (ss.get("s_name") or ("أنت" if AR else "you")).strip()
    role, level = ss.get("s_role") or "Data Analyst", ss.get("s_level") or "Junior"
    kind, diff, total = ss.get("s_kind") or "Technical", ss.get("s_diff") or "Adaptive", ss.get("s_total") or 5

    def m(key, value):
        return f'<mark style="--hl:{HIGHLIGHT[key]}">{esc(value)}</mark>'

    kind_txt = {"Technical": "Technical", "Behavioral": "Behavioral", "Mixed": "Technical and behavioral", "HR": "HR"}[kind]
    brief = t("brief", name=m("name", name), role=m("role", lbl(role, ROLE_AR)), level=m("level", LEVEL_AR[level] if AR else level.lower()),
              kind=m("kind", KIND_AR[kind] if AR else kind_txt), diff=m("diff", DIFF_AR[diff] if AR else diff.lower()),
              n=m("n", t("n_questions", n=total)))
    notes = " ".join(x for x in [t("minutes", m=total * 3), t("adaptive_note") if diff == "Adaptive" else "", t("marked_note"), t("content_note")] if x)
    step_colors = ["#12A07A", "#F2560F", "#D0306B"]
    steps = "".join(f'<div class="step" style="--c:{c};--cn:{on_colour(c)}"><b>{i}</b><span>{esc(x)}</span></div>'
                    for i, (x, c) in enumerate(zip(STR["steps"][1 if AR else 0], step_colors), 1))
    with st.container(key="hero"):
        ui(f'<div class="brief">{brief}</div><div class="note">{esc(notes)}</div><div class="steps">{steps}</div>')

    with st.container(key="setup"):
        preset_options = ["Custom", "Data Analyst", "Behavioral"]
        preset_labels = {"Custom": t("preset_custom"), "Data Analyst": t("preset_analyst"), "Behavioral": t("preset_behavioral")}
        preset = st.radio(t("preset"), preset_options, index=None, horizontal=True, key="s_preset",
                          format_func=lambda value: preset_labels[value])
        if preset == "Data Analyst":
            ss["s_role"], ss["s_level"], ss["s_kind"], ss["s_diff"], ss["s_total"] = "Data Analyst", "Junior", "Technical", "Adaptive", 5
        elif preset == "Behavioral":
            ss["s_role"], ss["s_level"], ss["s_kind"], ss["s_diff"], ss["s_total"] = "Data Analyst", "Mid-level", "Behavioral", "Adaptive", 6
        c1, c2 = st.columns([1, 1.4], gap="medium")
        c1.text_input(t("your_name"), value=None, key="s_name")
        c2.selectbox(t("role"), ROLES, index=None, key="s_role", format_func=lambda r: f"{ROLE_AR[r]} · {r}" if AR else r)
        d1, d2, d3 = st.columns([1.15, 1.15, 1], gap="medium")
        d1.radio(t("experience"), LEVELS, index=None, key="s_level", horizontal=True, label_visibility="visible",
                 format_func=lambda v: lbl(v, LEVEL_AR))
        d2.radio(t("qtype"), KINDS, index=None, key="s_kind", horizontal=True, label_visibility="visible",
                 format_func=lambda v: lbl(v, KIND_AR))
        d3.radio(t("difficulty"), DIFFICULTIES, index=None, key="s_diff", horizontal=True, label_visibility="visible",
                 format_func=lambda v: lbl(v, DIFF_AR))
        with st.expander(t("how_chosen")):
            ui(f'<div class="note" style="margin:.2rem 0 .6rem">{esc(t("how_chosen_note"))}</div>')
            x1, x2, x3, x4 = st.columns(4)
            x1.slider(t("temperature"), 0.0, 2.0, value=None, step=0.05, key="s_temp")
            x2.slider("Top-k", 0, 8, value=None, key="s_topk")
            x3.slider("Top-p", 0.1, 1.0, value=None, step=0.05, key="s_topp")
            x4.slider(t("votes"), 1, 15, value=None, step=2, key="s_votes")
        e1, e2 = st.columns([1.6, 1], gap="large", vertical_alignment="bottom")
        e1.slider(t("nq"), 3, 10, value=None, key="s_total")
        start = e2.button(t("start"), type="primary", width="stretch")
    ui(f'<div class="fine">{esc(t("engine_note", p=provider.label, e=toolkit.embedder.name))}</div>')

    if start:
        cfg = {"candidate": (ss.get("s_name") or "Candidate").strip() or "Candidate", "role": role, "level": level, "kind": kind,
               "difficulty_mode": diff, "total": total,
               "decoding": {"temperature": ss.get("s_temp", 0.7), "top_k": ss.get("s_topk", 3), "top_p": ss.get("s_topp", 0.9), "votes": ss.get("s_votes", 5)}}
        ss.iv = interview.start(cfg, provider, toolkit)
        ss.sid = store.create_session(ss.iv["config"], provider.label)
        ss.report, ss.confirm_exit = None, False
        st.rerun()


DEMO_EXTRA = (" For example, in a recent project I applied this step by step, because it directly affects the result, "
              "and I would verify it by testing on a small sample and measuring the outcome before and after.")


def demo_answer(q: dict, quality: str) -> str:
    base = BY_ID.get(q["id"].split("~")[0])
    ref = q.get("reference") or (base.reference if base else "")
    if q.get("source") == "followup" and q.get("concepts"):
        concept = q["concepts"][0]["name"]
        sentence = next((s for s in ref.replace(";", ".").split(". ") if any(p in s.lower() for p in q["concepts"][0]["patterns"])), ref)
        strong = f"Good point about {concept}. {sentence.strip().rstrip('.')}. This matters because it changes the result, and I would check it with a quick test."
    else:
        strong = ref + ("" if q.get("kind") in ("behavioral", "hr") else DEMO_EXTRA)
    words = ref.split()
    partial = " ".join(words[: max(8, int(len(words) * 0.45))]).rstrip(",;") + "."
    weak = "I think it is something related to this topic, but honestly I am not sure about the details."
    return {"strong": strong, "partial": partial, "weak": weak}[quality]


def fill_demo(quality: str, key: str):
    ss[key] = demo_answer(ss.iv["question"], quality)


def finish() -> None:
    ss.report = build_report(ss.iv)
    store.complete(ss.sid, ss.report)
    ss.iv["status"] = "completed"


SRC_STYLE = {"bank": ("#ECEBE6", "#15171C"), "llm": ("#ECE8FF", "#4B34C9"), "followup": ("#FFEFD0", "#7A4500"), "clarify": ("#FFE6DC", "#9A3208")}


def page_interview(iv: dict) -> None:
    cfg, q = iv["config"], iv["question"]
    segs = []
    for i in range(1, cfg["total"] + 1):
        if i <= len(iv["history"]):
            segs.append(f'<div class="seg done" style="--c:{pen(iv["history"][i - 1]["evaluation"]["overall"])}">{i}</div>')
        else:
            segs.append(f'<div class="seg{" now" if i == iv["number"] else ""}">{i}</div>')
    ui(f"""<div class="progress">{''.join(segs)}</div><div class="context">{esc(t('context', role=lbl(cfg['role'], ROLE_AR),
        level=lbl(cfg['level'], LEVEL_AR) if AR else cfg['level'].lower(), kind=KIND_AR[cfg['kind']] if AR else cfg['kind'].lower(),
        diff=DIFF_AR.get(iv['difficulty']) if AR else iv['difficulty'].lower(), adapt=t('adapt_suffix') if iv['adaptive'] else ''))}</div>""")

    left, right = st.columns([1.65, 1], gap="large")
    with left:
        src = q.get("source", "bank")
        note = t(f"src_{src}") + (t("llm_down") if iv.get("question_meta", {}).get("fallback_reason") else "")
        bg, fg = SRC_STYLE.get(src, SRC_STYLE["bank"])
        ar_text = (q.get("meta") or {}).get("text_ar") or QUESTION_AR.get(q["id"].split("~")[0], "")
        n = iv["number"]
        ss.setdefault(f"t0_{ss.sid}_{n}", time.time())
        with st.container(key="qcard"):
            ui(f'<div class="q-label" style="--qbg:{bg};--qfg:{fg}">{esc(t("question_of", n=iv["number"], t=cfg["total"]))} {esc(note)}</div>'
               f'<div class="question">{esc(q["text"])}</div>' + (f'<div class="question-ar">{esc(ar_text)}</div>' if AR and ar_text else ""))
            speak_button(q["text"], ss[f"t0_{ss.sid}_{n}"])
            with st.expander(t("tip_title")):
                kind = q.get("kind", "technical")
                if kind == "behavioral":
                    star_c = [("#ECEBE6", "#15171C"), ("#DDF3EA", "#095A40"), ("#FFEFD0", "#7A4500"), ("#FFE3EC", "#A3184F"), ("#ECE8FF", "#4B34C9")]
                    chips = "".join(f'<span style="--sb:{b};--sf:{f}">{esc(x)}</span>' for x, (b, f) in zip(STR["star"][1 if AR else 0], star_c))
                    ui(f'<div class="note" style="margin:0">{esc(t("tip_behavioral"))}</div><div class="star">{chips}</div>')
                else:
                    ui(f'<div class="note" style="margin:0">{esc(t("tip_hr") if kind == "hr" else t("tip_technical"))}</div>')
        mode = st.radio(t("answer_by"), ["Typing", "Speaking"], index=None, key=f"mode_{n}", horizontal=True,
                        label_visibility="visible", format_func=lambda v: t(v.lower()))
        if mode == "Speaking":
            audio = st.audio_input(t("record"), key=f"audio_{n}")
            backend = stt_backend()
            if audio is not None:
                if backend and f"tx_{n}" not in ss:
                    with st.spinner(backend):
                        ss[f"voice_{n}"] = transcribe(audio.getvalue()) or ""
                    ss[f"tx_{n}"] = True
                st.caption(t("transcribed", b=backend) if backend else t("stt_missing"))
            answer_key = f"voice_{n}"
            answer = st.text_area(t("what_said"), height=160, key=answer_key)
        else:
            answer_key = f"answer_{n}"
            answer = st.text_area(t("your_answer"), height=224, key=answer_key, label_visibility="collapsed", placeholder=t("placeholder"))
        b1, b2 = st.columns(2)
        submit = b1.button(t("submit"), type="primary", width="stretch")
        if b2.button(t("end"), width="stretch"):
            ss.confirm_exit = True
        if ss.confirm_exit:
            st.warning(t("end_now", k=len(iv["history"])))
            y, no = st.columns(2)
            if y.button(t("end_yes"), type="primary", width="stretch"):
                ss.confirm_exit = False
                finish()
                st.rerun()
            if no.button(t("keep"), width="stretch"):
                ss.confirm_exit = False
                st.rerun()
        with st.expander("🧪 " + t("demo_title")):
            ui(f'<div class="fine" style="margin:0 0 .6rem">{esc(t("demo_note"))}</div>')
            d1, d2, d3 = st.columns(3)
            d1.button(t("demo_strong"), key=f"demo_s_{n}", on_click=fill_demo, args=("strong", answer_key), width="stretch")
            d2.button(t("demo_partial"), key=f"demo_p_{n}", on_click=fill_demo, args=("partial", answer_key), width="stretch")
            d3.button(t("demo_weak"), key=f"demo_w_{n}", on_click=fill_demo, args=("weak", answer_key), width="stretch")

    with right:
        with st.container(key="margin"):
            if iv["history"]:
                last = iv["history"][-1]
                ev = last["evaluation"]
                strengths = ev.get("strengths_ar") if AR else ev["strengths"]
                weaknesses = ev.get("weaknesses_ar") if AR else ev["weaknesses"]
                notes = "".join(f'<div class="pen" style="color:{GOOD}"><em>{esc(t("worked"))}:</em> {esc(s)}</div>' for s in (strengths or [])[:2])
                notes += "".join(f'<div class="pen" style="color:{WEAK}"><em>{esc(t("fell_short"))}:</em> {esc(w)}</div>' for w in (weaknesses or [])[:2])
                reason = last["decision"].get("reason_ar") if AR and last["decision"].get("reason_ar") else last["decision"]["reason"]
                sig = ev.get("signals", {})
                ins = [(sig.get("words", 0), t("ins_words"), "#ECEBE6", "#15171C"), (len(ev.get("matched_terms") or []), t("ins_terms"), "#DDF3EA", "#095A40"),
                       (sig.get("filler_count", 0), t("ins_filler"), "#FFE3EC" if sig.get("filler_count", 0) else "#F1F0EC", "#A3184F" if sig.get("filler_count", 0) else "#555A66"),
                       (mmss(last.get("seconds")), t("ins_time"), "#FFEFD0", "#7A4500")]
                ins_html = '<div class="ins">' + "".join(f'<div style="--ib:{b};--if:{f}"><b>{v}</b><span>{esc(l)}</span></div>' for v, l, b, f in ins) + "</div>"
                ui(f"""<div class="m-label">{esc(t('last_answer'))}</div><div class="m-score" style="color:{pen(ev['overall'])}">{ev['overall']:.0f}</div>
                    <div class="m-out">{esc(t('out_of'))}</div>{ins_html}{marks(ev)}{notes}<div class="decision">➜ {esc(reason)}</div>""")
                ui(f'<div class="m-label" style="margin-top:1.4rem">{esc(t("earlier"))}</div>')
                with st.container(height=260, border=False):
                    for item in reversed(iv["history"]):
                        s = item["evaluation"]["overall"]
                        short = item["answer"][:160] + ("…" if len(item["answer"]) > 160 else "")
                        ui(f'<div class="t-item"><span class="t-s" style="color:{pen(s)}">{s:.0f}</span><div class="t-q ltr">{esc(item["question"])}</div>'
                           f'<div class="t-a ltr">{esc(short)}</div></div>')
            else:
                ui(f'<div class="m-label">{esc(t("marks"))}</div><div class="note" style="margin:0 0 .8rem">{esc(t("marks_empty"))}</div>'
                   + "".join(f'<div class="mark-row"><span class="sw" style="background:{CRIT_COLOR[c]}"></span><span>{esc(crit_label(c))}</span>'
                             f'<div class="scale pass"></div><b></b></div>' for c in WEIGHTS))

    if submit:
        if not (answer or "").strip():
            st.toast(t("write_first"))
            return
        with st.spinner(t("marking")):
            item = interview.submit(iv, answer, mode.lower(), provider, toolkit, seconds=time.time() - ss.get(f"t0_{ss.sid}_{iv['number']}", time.time()))
        store.save_answer(ss.sid, item)
        if iv["status"] == "completed":
            finish()
        st.rerun()


def page_complete() -> None:
    render_report(ss.report, key=str(ss.sid))
    if st.button(t("another"), type="primary"):
        ss.iv, ss.report = None, None
        st.rerun()


def page_dashboard() -> None:
    ui(f'<div class="page-title">{esc(t("dash_title"))}</div>')
    rows = store.sessions()
    if not rows:
        ui(f'<div class="note">{esc(t("dash_empty"))}</div>')
        return
    done = sorted([r for r in rows if r["status"] == "completed" and r["overall_score"] is not None], key=lambda r: r["id"])
    scores = [r["overall_score"] for r in done]
    practice_dates = sorted({r["created_at"].date() for r in done}, reverse=True)
    streak = 0
    if practice_dates:
        from datetime import date, timedelta
        cursor = practice_dates[0]
        for practice_date in practice_dates:
            if practice_date == cursor:
                streak += 1
                cursor -= timedelta(days=1)
            else:
                break
    tiles = [(len(rows), t("interviews"), "#ECEBE6", "#15171C"),
             (f"{mean(scores):.0f}" if scores else "–", t("avg"), "#DDF3EA", "#095A40"),
             (f"{max(scores):.0f}" if scores else "–", t("best"), "#ECE8FF", "#4B34C9"),
             (f"{scores[-1] - scores[-2]:+.0f}" if len(scores) > 1 else "–", t("change"), "#FFEFD0", "#7A4500"),
             (f"{streak}", t("streak"), "#FFE3EC", "#A3184F")]
    ui('<div class="stats">' + "".join(f'<div class="stat" style="--bg:{bg};--fg:{fg}"><b>{v}</b><span>{esc(l)}</span></div>' for v, l, bg, fg in tiles) + "</div>")

    reports = [store.report(r["id"]) for r in done]
    reports = [r for r in reports if r and r.get("question_count")]
    g1, g2 = st.columns([1.25, 1], gap="large")
    with g1:
        ui(f'<div class="h3" style="margin-top:.4rem">{esc(t("trend"))}</div>')
        if len(scores) > 1:
            fig = go.Figure(go.Scatter(x=[f"#{r['id']}" for r in done], y=scores, mode="lines+markers", line=dict(color="#6B4EFF", width=3, shape="spline"),
                                       marker=dict(size=11, color=[pen(s) for s in scores], line=dict(color="#fff", width=2)),
                                       fill="tozeroy", fillcolor="rgba(59,91,219,0.08)", hovertemplate="%{x}: %{y:.0f}<extra></extra>"))
            fig.add_hline(y=75, line_dash="dash", line_color="#8A8E98", line_width=1)
            fig.update_yaxes(range=[0, 100], gridcolor="#E4E2DA", zeroline=False, tickvals=[0, 25, 50, 75, 100])
            fig.update_xaxes(showgrid=False)
            plot(fig, "trend", 250)
        else:
            ui(f'<div class="panel"><div class="note" style="margin:0">{esc(t("need_two"))}</div></div>')
    with g2:
        ui(f'<div class="h3" style="margin-top:.4rem">{esc(t("crit_avg"))}</div>')
        if reports:
            avg = {c: mean(r["criterion_averages"][c] for r in reports) for c in WEIGHTS}
            ui('<div class="panel">' + marks(avg, colors=CRIT_COLOR, bars=True) + "</div>")
            topic_sc = defaultdict(list)
            for r in reports:
                for tp, s in (r.get("topic_scores") or {}).items():
                    topic_sc[tp].append(s)
            weak = sorted(((tp, mean(v)) for tp, v in topic_sc.items()), key=lambda x: x[1])[:3]
            if weak:
                ui(f'<div class="detail-label">{esc(t("weak_topics"))}</div>' + "".join(
                    f'<div class="trail"><b style="color:{pen(s)}">{s:.0f}</b> &nbsp; {esc(topic_label(tp))}</div>' for tp, s in weak))

    ui(f'<div class="h3">{esc(t("all_sessions"))}</div>')
    st.dataframe([{t("col_date"): r["created_at"].strftime("%Y-%m-%d %H:%M"), t("col_role"): lbl(r["role"], ROLE_AR), t("col_level"): lbl(r["level"], LEVEL_AR),
                   t("col_type"): lbl(r["kind"], KIND_AR), t("col_status"): t(r["status"]), t("col_score"): r["overall_score"]} for r in rows],
                 width="stretch", hide_index=True,
                 column_config={t("col_score"): st.column_config.ProgressColumn(t("col_score"), min_value=0, max_value=100, format="%.0f")})
    labels = {r["id"]: f"#{r['id']}  {r['created_at']:%Y-%m-%d}  {lbl(r['role'], ROLE_AR)}" for r in rows}
    selected = st.selectbox(t("open"), list(labels), format_func=labels.get)
    rep = store.report(selected)
    if rep:
        render_report(rep, key=f"h{selected}")
    else:
        ui(f'<div class="note">{esc(t("unfinished"))}</div>')


SAMPLE = ("da-m1", "An INNER JOIN returns only the rows that match in both tables on the join condition. A LEFT JOIN keeps all rows "
          "from the left table, and when there is no match the right-side columns are NULL. For example, joining customers to orders "
          "with a LEFT JOIN shows customers with no orders, and I would check the row counts to verify nothing was duplicated.")


def stage(n: int, **fmt) -> None:
    lec, en_t, ar_t, en_d, ar_d = STAGES[n]
    c = STAGE_COLOR[n - 1]
    title, desc = (ar_t, ar_d) if AR else (en_t, en_d)
    ui(f'<div class="stage" style="--sc:{c};--sn:{on_colour(c)};--st:{c}1A;--sx:{readable(c, mix(c, PAPER, .10))}"><div class="stage-n">{n}</div><div><div class="stage-t">{esc(title)}'
       f'<span class="stage-l">{esc(t("lecture"))} {esc(lec)}</span></div><div class="stage-d">{esc(desc.format(**fmt))}</div></div></div>')


def kv(items) -> None:
    ui('<div class="kv">' + "".join(f'<div><b>{v}</b><span>{esc(l)}</span></div>' for v, l in items) + "</div>")


@torch.no_grad()
def seq_probs(model, text: str) -> dict:
    ids = torch.tensor([toolkit.tokenizer.encode(text, 96) or [toolkit.tokenizer.pad_id]])
    logits, _ = model(ids)
    p = torch.softmax(logits[0], -1)
    from masaar.question_bank import TOPICS
    return {tp: float(p[i]) for i, tp in enumerate(TOPICS)}


def page_hood() -> None:
    ui(f'<div class="page-title">{esc(t("hood_title"))}</div><div class="note">{esc(t("hood_note"))}</div>')
    options = {}
    if ss.iv and ss.iv["history"]:
        for h in ss.iv["history"]:
            options[t("hood_yours", n=h["number"])] = (h["question_id"].split("~")[0], h["answer"])
    options[t("hood_sample")] = SAMPLE
    choice = st.selectbox(t("hood_pick"), list(options))
    qid, default_answer = options[choice]
    question = BY_ID.get(qid, BY_ID[SAMPLE[0]])
    answer = st.text_area(t("hood_edit"), default_answer, height=130, key=f"uth_{choice}")
    ui(f'<div class="fine ltr">{esc(question.text)}</div>')
    ev = evaluate(question, answer, toolkit)
    meta = toolkit.meta

    stage(1, m=len(toolkit.tokenizer.merges))
    toks = toolkit.tokenizer.tokenize(answer)
    tint = ["#ECEBE6", "#DDF3EA", "#ECE8FF", "#FFEFD0", "#FFE3EC", "#DDF4F8"]
    word_i, chips = 0, []
    for tok in toks[:90]:
        chips.append(f'<span style="--tb:{tint[word_i % 6]}">{esc(tok.replace("</w>", ""))}</span>')
        if tok.endswith("</w>"):
            word_i += 1
    ui('<div class="tokens">' + "".join(chips) + ("…" if len(toks) > 90 else "") + "</div>")
    kv([(ev["signals"]["words"], "words"), (len(toks), "tokens"), (f'{ev["signals"]["tokens_per_word"]:.2f}', "tokens / word"),
        (len(toolkit.tokenizer), "vocabulary")])

    w2v = toolkit.extra["word2vec"]
    wm = meta.get("word2vec", {})
    stage(2, v=wm.get("vocab", 0), d=wm.get("dim", 0))
    present = [w for w in dict.fromkeys(w2v_words(answer)) if w in w2v.index and len(w) > 3]
    if present:
        w1, w2 = st.columns([1, 1.4], gap="large")
        with w1:
            prefer = [w for w in present if any(w in c.lower() for c in ev["covered_concepts"])] or present
            word = st.selectbox("Word", present, index=present.index(prefer[0]), key="uth_w2v")
            neigh = w2v.most_similar(word, 8)
            ui("".join(f'<div class="trail ltr"><b style="color:{readable("#12A07A", CARD)}">{s_:.2f}</b> &nbsp; {esc(w)}</div>' for w, s_ in neigh))
        with w2:
            pick = [word] + [w for w, _ in neigh] + [w for x in present[:4] if x != word for w, _ in w2v.most_similar(x, 3)]
            pick = list(dict.fromkeys(pick))[:24]
            with torch.no_grad():
                e = torch.nn.functional.normalize(w2v.v.weight[[w2v.index[w] for w in pick]], dim=-1)
                e = e - e.mean(0)
                _, _, v = torch.linalg.svd(e, full_matrices=False)
                xy = (e @ v[:2].T).numpy()
            colors = ["#D0306B" if w == word else ("#12A07A" if w in dict(neigh) else "#E0A000") for w in pick]
            fig = go.Figure(go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="markers+text", text=pick, textposition="top center",
                                       marker=dict(size=[16 if w == word else 10 for w in pick], color=colors, line=dict(color="#fff", width=1.5))))
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False)
            plot(fig, "uth_w2v_plot", 320)
    else:
        ui('<div class="note">—</div>')

    stage(3)
    names = ["RNN", "LSTM", "GRU", "Transformer"]
    keys = ["rnn_classifier", "lstm_classifier", "gru_classifier", "topic_classifier"]
    accs = [100 * meta.get(k, {}).get("test_accuracy", 0) for k in keys]
    params = [meta.get(k, {}).get("parameters", 0) for k in keys]
    s1, s2 = st.columns([1, 1.1], gap="large")
    with s1:
        fig = go.Figure(go.Bar(x=names, y=accs, marker_color=["#8A8E98", "#0E8FA3", "#E0A000", "#6B4EFF"],
                               text=[f"{a:.1f}%<br><span style='font-size:10px'>{p_ / 1000:.0f}k params</span>" for a, p_ in zip(accs, params)],
                               textposition="outside"))
        fig.update_yaxes(range=[min(accs) - 15, 102], title="held-out accuracy %")
        plot(fig, "uth_seq_models", 300)
    with s2:
        models = {"RNN": toolkit.extra["rnn"], "LSTM": toolkit.extra["lstm"], "GRU": toolkit.gru}
        probs = {n_: seq_probs(m_, answer) for n_, m_ in models.items()}
        probs["Transformer"] = toolkit.topic_probs(answer)
        rows = ""
        for n_ in names:
            top = max(probs[n_], key=probs[n_].get)
            right = top == question.topic
            rows += (f'<tr><td><b>{n_}</b></td><td>{esc(topic_label(top))}</td><td style="text-align:end;color:{GOOD if right else WEAK}">'
                     f'<b>{probs[n_][top]:.2f}</b> {"✓" if right else "✗"}</td></tr>')
        ui(f'<div class="panel"><div class="m-label">Predicted topic for this answer · correct: {esc(topic_label(question.topic))}</div>'
           f'<table style="width:100%;font-size:.9rem;line-height:2">{rows}</table></div>')
    tokens, attn = toolkit.attention(answer, 20)
    a1, a2, _ = st.columns([1, 1, 3])
    layer = a1.selectbox("Layer", list(range(1, len(attn) + 1)), key="uth_layer") - 1
    head = a2.selectbox("Head", list(range(1, attn[0].shape[0] + 1)), key="uth_head") - 1
    labels = [f"{i}·{x.replace('</w>', '')}" for i, x in enumerate(tokens)]
    fig = go.Figure(go.Heatmap(z=attn[layer][head].numpy(), x=labels, y=labels, colorscale=[[0, "#FFFFFF"], [0.5, "#B7A9FF"], [1, "#6B4EFF"]],
                               showscale=False, hovertemplate="%{y} → %{x}: %{z:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-50)
    plot(fig, "uth_attn", 360)

    stage(4, e=toolkit.embedder.name)
    emb = toolkit.embedder
    e1, e2 = st.columns([1, 1.3], gap="large")
    with e1:
        kv([(f"{emb.similarity(answer, question.reference):.2f}", "cos(answer, model answer)"), (f"{emb.similarity(answer, question.text):.2f}", "cos(answer, question)")])
    with e2:
        vecs = emb.embed([answer] + [q.text + " " + q.reference for q in BANK])
        sims = vecs[1:] @ vecs[0]
        ui("".join(f'<div class="trail ltr"><b style="color:{readable("#12A07A", CARD)}">{sims[i]:.2f}</b> &nbsp; {esc(BANK[i].text)}</div>' for i in sims.argsort()[::-1][:3]))

    stage(5)
    r1, r2 = st.columns([1, 1.25], gap="large")
    with r1:
        ui(f'<div class="panel"><div class="m-score" style="color:{pen(ev["overall"])}">{ev["overall"]:.0f}</div>'
           f'<div class="m-out ltr">overall = 0.25·technical + 0.15·each other criterion</div>{marks(ev)}</div>')
        ui(f'<div class="detail-label">✓</div><div class="ltr">{"".join(f"<mark style=--hl:#BFEBDD>{esc(c)}</mark> " for c in ev["covered_concepts"]) or "—"}</div>'
           f'<div class="detail-label">✗</div><div class="ltr">{"".join(f"<mark style=--hl:#FFC9B3>{esc(c)}</mark> " for c in ev["missing_concepts"]) or "—"}</div>')
    with r2:
        ui(f'<div class="panel ltr answer-hl" style="font-size:.92rem">{highlight(answer, ev.get("matched_terms"))}</div>')
        ui("".join(f'<div class="formula"><b style="color:{readable(CRIT_COLOR[c], PAPER)}">{CRITERION_LABEL[c]} {ev[c]:.0f}</b> = {esc(f)}<br>'
                   f'<span style="color:var(--pencil)">{esc(RUBRIC[c])}</span></div>' for c, f in ev["explain"].items()))

    moe = ev["moe"]
    stage(6, mae=meta.get("moe_evaluator", {}).get("test_mae_points", 0))
    m1, m2 = st.columns([1, 1.25], gap="large")
    with m1:
        ui('<div class="panel">' + marks(moe["router"], keys=EXPERT_NAMES, names={e: expert_label(e) + (" ✓" if e in moe["selected"] else "") for e in EXPERT_NAMES},
                                         colors=EXPERT_COLOR, bars=True, scale=1.0) + "</div>")
        kv([(f'{moe["overall"]:.0f}', "MoE"), (f'{ev["overall"]:.0f}', "rubric"), (f'{moe["agreement_mae"]:.1f}', "mean gap")])
    with m2:
        st.dataframe([{"Expert": expert_label(e), "w": moe["weights"][e], **{CRITERION_LABEL[c][:11]: v for c, v in moe["experts"][e].items()}} for e in EXPERT_NAMES],
                     hide_index=True, width="stretch")
        saved = [d["details"]["signals"] for d in store.answered(300) if d["details"].get("signals")]
        if len(saved) >= 4:
            x = torch.tensor([[sg[f] for f in FEATURES] for sg in saved], dtype=torch.float32)
            with torch.no_grad():
                _, p_, mk, _, _ = toolkit.moe(x)
            util = expert_utilization(mk)
            fig = go.Figure(go.Bar(x=[expert_label(e) for e in EXPERT_NAMES], y=util, marker_color=[EXPERT_COLOR[e] for e in EXPERT_NAMES],
                                   text=[f"{u:.0f}%" for u in util], textposition="outside"))
            fig.update_yaxes(range=[0, max(util) * 1.3], showticklabels=False, showgrid=False)
            plot(fig, "uth_util", 170)
            ui(f'<div class="fine">{len(saved)} saved answers · load-balancing loss {float(load_balancing_loss(p_, mk)):.2f} (1.00 = even)</div>')

    stage(7)
    pool = [q for q in candidates(question.role or "Data Analyst", "Technical" if question.kind == "technical" else "Behavioral") if q.id != question.id]
    dec = decide(ev, question.difficulty, True, False)
    logits = candidate_logits(pool, dec.difficulty, {question.topic}, question.topic, dec.action)
    d1, d2, d3, d4 = st.columns(4)
    temp = d1.slider(t("temperature"), 0.05, 2.0, 0.7, 0.05, key="uth_t")
    topk = d2.slider("Top-k", 0, len(pool), 3, key="uth_k")
    topp = d3.slider("Top-p", 0.1, 1.0, 0.9, 0.05, key="uth_p")
    votes = d4.slider(t("votes"), 1, 15, 5, 2, key="uth_v")
    probs_ = filtered_probs(logits, temp, topk, topp)
    gen = torch.Generator().manual_seed(0)
    draws = [sample(logits, temp, topk, topp, gen) for _ in range(votes)]
    winner = self_consistent(draws)
    fig = go.Figure(go.Bar(y=[f"{q.difficulty} · {q.text[:40]}…" for q in pool], x=probs_.tolist(), orientation="h",
                           marker_color=["#F2560F" if i == winner else "#D9D3FA" for i in range(len(pool))],
                           text=[f"{p:.2f} · {draws.count(i)} votes" if draws.count(i) else f"{p:.2f}" for i, p in enumerate(probs_.tolist())],
                           textposition="outside"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 1.15], tickformat=".0%")
    plot(fig, "uth_dec", 60 + 34 * len(pool))
    ui(f'<div class="fine">{esc(dec.reason_ar if AR else dec.reason)} · self-consistency picked: <b>{esc(pool[winner].text)}</b></div>')

    lm_meta = meta.get("tiny_lm", {})
    stage(8, p=f'{lm_meta.get("parameters", 0):,}', b=lm_meta.get("val_perplexity_before", "?"), a=lm_meta.get("val_perplexity", "?"), s=lm_meta.get("best_step", "?"))
    l1, l2 = st.columns([1, 1.2], gap="large")
    with l1:
        curve = lm_meta.get("curve", [])
        if curve:
            fig = go.Figure()
            fig.add_scatter(x=[c[0] for c in curve], y=[c[1] for c in curve], name="train", line=dict(color="#6B4EFF", width=2))
            fig.add_scatter(x=[c[0] for c in curve], y=[c[2] for c in curve], name="held-out", line=dict(color="#D0306B", width=2))
            fig.add_vline(x=lm_meta.get("best_step", 0), line_dash="dash", line_color="#12A07A")
            fig.update_yaxes(type="log", title="perplexity")
            fig.update_xaxes(title="training step")
            fig.update_layout(legend=dict(orientation="h", y=1.14, x=0))
            plot(fig, "uth_lm_curve", 280, legend=True)
        ui(f'<div class="fine">Dashed line: early-stopping checkpoint (lowest held-out perplexity). '
           f'Train perplexity {lm_meta.get("train_perplexity")} vs held-out {lm_meta.get("val_perplexity")}: '
           f'{lm_meta.get("train_tokens", 0):,} training tokens is far too little for a language model, which is why big models need big data.</div>')
    with l2:
        prompt_text = st.text_input("Prompt", "how would you", key="uth_lm_prompt")
        lm = toolkit.extra["lm"]
        f_ = next_logits_fn(lm)
        tok = toolkit.tokenizer
        ids = tok.encode(prompt_text) or [tok.vocab["<cls>"]]
        eos = tok.vocab["<cls>"]
        greedy_out = beam_search(f_, ids, beams=1, steps=18, eos=eos)[0][0]
        beam_out = beam_search(f_, ids, beams=4, steps=18, eos=eos)[0][0]
        g = torch.Generator().manual_seed(int(st.number_input("Sampling seed", 0, 999, 7, key="uth_lm_seed")))
        samp = list(ids)
        for _ in range(18):
            nxt = sample(f_(samp), 0.9, 0, 0.9, g)
            samp.append(nxt)
            if nxt == eos:
                break
        for label, out_ids, c in (("Greedy", greedy_out, "#6B4EFF"), ("Beam search · 4 beams", beam_out, "#E0A000"), ("Top-p sampling · T 0.9, p 0.9", samp, "#F2560F")):
            text = tok.decode([i for i in out_ids if i != eos])
            ui(f'<div class="trail ltr"><b style="color:{readable(c, PAPER)}">{label}</b><br>{esc(text)}</div>')

    stage(9)
    p1, p2 = st.columns([1, 1.6], gap="large")
    with p1:
        shot = st.radio("Prompt", ["Zero-shot", "Few-shot"], index=1, key="uth_shot", horizontal=True)
        budget = st.slider("Context budget (tokens)", 200, 2000, 1200, 50, key="uth_budget")
        hist = ss.iv["history"] if ss.iv else []
        cfg = ss.iv["config"] if ss.iv else {"role": question.role or "Data Analyst", "level": "Junior", "kind": "Technical"}
        prompt = build_question_prompt(cfg, hist, dec.difficulty, shot == "Few-shot", toolkit.tokenizer, budget)
        s_ = prompt["stats"]
        kv([(s_["tokens"], f'/ {s_["budget"]} tokens'), (s_["turns_included"], "turns kept"), (s_["turns_dropped"], "turns dropped")])
        ui(f'<div class="fine">{esc(provider.label)}</div>')
    with p2:
        st.code("SYSTEM:\n" + prompt["system"] + "\n\nUSER:\n" + prompt["messages"][0]["content"], language="text", wrap_lines=True)

    stage(10)
    k1, k2 = st.columns([1, 1.2], gap="large")
    with k1:
        kv_heads = st.radio("Attention", ["MHA · 8 KV heads", "GQA · 2 KV heads", "MQA · 1 KV head"], index=1, key="uth_kvh", horizontal=True)
        steps = st.slider("Tokens to generate", 32, 256, 128, 32, key="uth_steps")
        if st.button("▶ Run generation", key="uth_run"):
            n_kv = int(kv_heads.split("·")[1].split()[0])
            torch.manual_seed(0)
            lm_ = TinyCausalLM(vocab_size=len(toolkit.tokenizer), d_model=64, n_heads=8, n_kv_heads=n_kv, n_layers=3).eval()
            prompt_ids = toolkit.tokenizer.encode(answer, 32) or [1]
            a, ta = generate(lm_, prompt_ids, steps, use_cache=False)
            b, tb = generate(lm_, prompt_ids, steps, use_cache=True)
            ss.kv_result = {"same": a == b, "no_cache": ta, "cache": tb, "heads": kv_heads, "steps": steps}
        r = ss.get("kv_result")
        if r:
            kv([(f'{r["no_cache"] * 1000:.0f} ms', "no cache"), (f'{r["cache"] * 1000:.0f} ms', "KV cache"), (f'{r["no_cache"] / max(r["cache"], 1e-9):.1f}×', "faster")])
            ui(f'<div class="fine">{r["steps"]} tokens, {esc(r["heads"])}. Identical output: {"✓" if r["same"] else "✗"}.</div>')
        seq = st.select_slider("Context length", [512, 2048, 8192, 32768], value=8192, key="uth_seq")
        mem = [kv_cache_bytes(32, h, 128, seq) / 2**30 for h in (32, 8, 1)]
        fig = go.Figure(go.Bar(y=["MHA · 32", "GQA · 8", "MQA · 1"], x=mem, orientation="h", marker_color=["#6B4EFF", "#E0A000", "#12A07A"],
                               text=[f"{v:.2f} GB" for v in mem], textposition="outside"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="KV cache GB (32 layers, head 128, FP16)", range=[0, max(mem) * 1.3])
        plot(fig, "uth_kvmem", 190)
    with k2:
        texts = [q.text + " " + q.reference for q in BANK]
        ids_b = pad_batch([toolkit.tokenizer.encode(x, 96) for x in texts], toolkit.tokenizer.pad_id, 96)
        with torch.no_grad():
            p_fp = toolkit.classifier(ids_b)[0].softmax(-1)
            qclf = quantize_int8(toolkit.classifier)
            p_q = qclf(ids_b)[0].softmax(-1)
        agree_q = float((p_fp.argmax(-1) == p_q.argmax(-1)).float().mean())
        ui('<div class="m-label">INT8 quantisation</div>')
        kv([(f"{linear_weight_bytes(toolkit.classifier) / 1024:.0f}→{linear_weight_bytes(qclf) / 1024:.0f} KB", "weights"),
            (f"{100 * agree_q:.0f}%", "same prediction"), (f"{float((p_fp - p_q).abs().max()):.3f}", "max prob change")])
        ui('<div class="m-label" style="margin-top:.8rem">Magnitude pruning</div>')
        amounts = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]
        agree = []
        for a_ in amounts:
            pm = magnitude_prune(toolkit.classifier, a_)
            with torch.no_grad():
                agree.append(100 * float((pm(ids_b)[0].argmax(-1) == p_fp.argmax(-1)).float().mean()))
        fig = go.Figure(go.Scatter(x=[int(100 * a_) for a_ in amounts], y=agree, mode="lines+markers", line=dict(color="#D0306B", width=3),
                                   marker=dict(size=9), hovertemplate="%{x}% weights removed: %{y:.0f}% same<extra></extra>"))
        fig.update_xaxes(title="% of weights set to zero")
        fig.update_yaxes(title="same prediction %", range=[0, 105])
        plot(fig, "uth_prune", 220)
        ui(f'<div class="fine">Measured on the {len(texts)} bank questions. Sparsity at 70 %: {100 * sparsity(magnitude_prune(toolkit.classifier, 0.7)):.0f}% of linear weights are zero.</div>')

    stage(11)
    rank = st.radio("Rank r", [1, 2, 4, 8], index=2, key="uth_rank", horizontal=True)
    if st.button("▶ Fine-tune with LoRA (~10 s)", key="uth_lora"):
        from masaar.nn.lora_demo import run_lora_demo
        with st.spinner("LoRA…"):
            ss.lora_result = run_lora_demo(toolkit, rank=rank)
    r = ss.get("lora_result")
    if r:
        kv([(f'{r["trainable_pct"]}%', f'{r["trainable_params"]:,} / {r["total_params"]:,} params trained'),
            (f'{100 * r["accuracy_before"]:.0f}% → {100 * r["accuracy_after"]:.0f}%', f'accuracy (chance {100 * r["chance"]:.1f}%)'),
            (f'{r["train_seconds"]} s', f'rank {r["rank"]}')])


if page_idx == 0:
    if ss.iv is None:
        page_setup()
    elif ss.iv["status"] == "completed":
        if ss.report is None:
            finish()
        page_complete()
        career_ui.hub_button(ss, AR)
    else:
        career_ui.focus_banner(ss, ui, esc, AR)
        page_interview(ss.iv)
elif page_idx == 1:
    page_dashboard()
elif page_idx == 3:
    career_ui.render(ss, ui, esc, AR, plot, provider, toolkit, store)
else:
    page_hood()
