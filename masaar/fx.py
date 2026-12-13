from __future__ import annotations

import streamlit as st

FX_CSS = """
.fx-on [data-fx="below"], .fx-on [data-fx="above"] { opacity: 0; will-change: transform, opacity; }
.fx-on [data-fx="below"] { transform: translate3d(0, 46px, 0) scale(.985); }
.fx-on [data-fx="above"] { transform: translate3d(0, -30px, 0) scale(.985); }
.fx-on [data-fx="in"] { transform: none;
  transition: opacity .65s cubic-bezier(.2,.7,.2,1) var(--fxd, 0ms), transform .8s cubic-bezier(.2,.7,.2,1) var(--fxd, 0ms); }

.fx-on .stApp { background-position: 0 calc(var(--sy, 0px) * -.22) !important; }

.fx-on .st-key-topbar { position: sticky; top: 8px; z-index: 100;
  transition: transform .4s cubic-bezier(.2,.7,.2,1), box-shadow .3s ease; }
.fx-on.fx-nav-stuck .st-key-topbar { box-shadow: 0 10px 30px rgba(21,23,28,.28); }
.fx-on.fx-nav-hidden .st-key-topbar { transform: translateY(calc(-100% - 24px)); }

#fx-route { position: fixed; left: 0; right: 0; top: 0; height: 5px; z-index: 99998; pointer-events: none; }
#fx-route b { position: absolute; inset: 0; transform-origin: left center; transform: scaleX(var(--p, 0));
  background: linear-gradient(90deg, #FF5A1F 0 25%, #FFB400 25% 50%, #6B4EFF 50% 75%, #12A07A 75% 100%); }
#fx-route i { position: absolute; top: 2.5px; left: calc(var(--p, 0) * 100%); width: 15px; height: 15px; border-radius: 50%;
  background: #FF5A1F; border: 3px solid #15171C; transform: translate(-50%, -50%); opacity: calc(var(--p, 0) * 40);
  box-shadow: 0 0 0 4px rgba(255,90,31,.22); transition: opacity .2s; }
#fx-sweep { position: fixed; left: 0; right: 0; top: 0; height: 7px; z-index: 99999; pointer-events: none; opacity: 0;
  transform: scaleX(0); transform-origin: left center;
  background: linear-gradient(90deg, #FF5A1F 0 25%, #FFB400 25% 50%, #6B4EFF 50% 75%, #12A07A 75% 100%); }
#fx-sweep.go { animation: fx-sweep .95s cubic-bezier(.65,0,.35,1); }
@keyframes fx-sweep { 0% { opacity: 1; transform: scaleX(0); } 55% { opacity: 1; transform: scaleX(1); } 100% { opacity: 0; transform: scaleX(1); } }

.fx-on .st-key-hub_list::after { content: ""; position: absolute; inset-inline-start: 21px; top: 24px; bottom: 24px; width: 4px; border-radius: 2px;
  background: #FF5A1F; transform-origin: top center; transform: scaleY(var(--fill, 0)); z-index: 0; pointer-events: none; }

@media (prefers-reduced-motion: reduce) {
  [data-fx] { opacity: 1 !important; transform: none !important; transition: none !important; }
  #fx-route, #fx-sweep { display: none !important; }
}
"""

FX_JS = r"""
(function () {
  try {
    if (window.__masaarFx) { window.__masaarFx.kick(); return; }
    if (window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    var D = document, R = D.documentElement;
    var ITEMS = '[class*="st-key-hub_row_"],[class*="st-key-hub_gap_"],.st-key-hub_detail,.st-key-hub_next,.stage,.stat,.final,.panel,.resource-card,.frame,.t-item,.hub-after';
    var COUNT = '.rs b,.final-score,.stat b';
    var lastTop = 0, lastKey = null, raf = 0, moT = 0;

    function scroller() { return D.querySelector('[data-testid="stMain"]') || D.querySelector('section.main') || D.scrollingElement; }
    function main() { return D.querySelector('[data-testid="stMainBlockContainer"]') || D.querySelector('.block-container') || D.body; }

    var bar = D.createElement('div'); bar.id = 'fx-route'; bar.appendChild(D.createElement('b')); bar.appendChild(D.createElement('i')); D.body.appendChild(bar);
    var sweep = D.createElement('div'); sweep.id = 'fx-sweep'; D.body.appendChild(sweep);
    R.classList.add('fx-on');

    function onScroll() {
      raf = 0;
      var s = scroller(); if (!s) return;
      var top = s.scrollTop, max = s.scrollHeight - s.clientHeight;
      bar.style.setProperty('--p', (max > 40 ? Math.min(1, top / max) : 0).toFixed(4));
      R.style.setProperty('--sy', Math.round(top) + 'px');
      var dy = top - lastTop;
      if (Math.abs(dy) > 8) {
        if (dy > 0 && top > 160) R.classList.add('fx-nav-hidden'); else if (dy < 0) R.classList.remove('fx-nav-hidden');
        lastTop = top;
      }
      if (top < 70) R.classList.remove('fx-nav-hidden');
      R.classList.toggle('fx-nav-stuck', top > 30);
      var list = D.querySelector('.st-key-hub_list');
      if (list) {
        var r = list.getBoundingClientRect();
        var f = (innerHeight * 0.6 - r.top) / Math.max(1, r.height);
        list.style.setProperty('--fill', Math.max(0, Math.min(1, f)).toFixed(3));
      }
    }
    D.addEventListener('scroll', function () { if (!raf) raf = requestAnimationFrame(onScroll); }, true);
    addEventListener('resize', onScroll);

    function ease(t) { return 1 - Math.pow(1 - t, 3); }
    function countUp(el) {
      var nodes = el.matches && el.matches(COUNT) ? [el] : (el.querySelectorAll ? el.querySelectorAll(COUNT) : []);
      Array.prototype.forEach.call(nodes, function (n) {
        if (!n.firstChild || n.firstChild.nodeType !== 3) return;
        var txt = n.dataset.cuT || n.textContent.trim();
        var m = /^([+−\-]?)(\d+(?:\.\d+)?)$/.exec(txt); if (!m) return;
        n.dataset.cuT = txt;
        var to = parseFloat(m[2]), dec = (m[2].split('.')[1] || '').length, t0 = performance.now(), dur = 850;
        (function step(now) {
          var k = Math.min(1, (now - t0) / dur);
          if (n.firstChild && n.firstChild.nodeType === 3) n.firstChild.nodeValue = m[1] + (to * ease(k)).toFixed(dec);
          if (k < 1) requestAnimationFrame(step);
        })(t0);
      });
    }

    var io = new IntersectionObserver(function (entries) {
      var k = 0;
      entries.forEach(function (e) {
        var el = e.target;
        if (e.isIntersecting) {
          el.style.setProperty('--fxd', Math.min(k++, 8) * 70 + 'ms');
          if (el.getAttribute('data-fx') !== 'in') { el.setAttribute('data-fx', 'in'); countUp(el); }
        } else {
          el.setAttribute('data-fx', e.boundingClientRect.top > innerHeight / 2 ? 'below' : 'above');
        }
      });
    }, { threshold: 0.06, rootMargin: '0px 0px -5% 0px' });

    function track() {
      var m = main(); if (!m) return;
      var items = Array.prototype.filter.call(m.querySelectorAll(ITEMS), function (i) { return !i.parentElement.closest(ITEMS); });
      var leaves = Array.prototype.filter.call(m.querySelectorAll('[data-testid="stElementContainer"]'), function (c) {
        return !c.closest(ITEMS) && !c.closest('.st-key-topbar') && !c.querySelector(ITEMS) && !c.querySelector('.st-key-topbar');
      });
      items.concat(leaves).forEach(function (el) {
        if (el.__fx || el.offsetHeight < 6) return;
        el.__fx = 1; io.observe(el);
      });
    }

    function cascade() {
      var s = scroller(); if (s && s.scrollTo) s.scrollTo({ top: 0, behavior: 'auto' });
      sweep.classList.remove('go'); void sweep.offsetWidth; sweep.classList.add('go');
      var vis = Array.prototype.filter.call(D.querySelectorAll('[data-fx]'), function (el) {
        var r = el.getBoundingClientRect(); return r.bottom > 0 && r.top < innerHeight;
      });
      vis.forEach(function (el) { el.setAttribute('data-fx', 'below'); });
      requestAnimationFrame(function () { requestAnimationFrame(function () {
        vis.forEach(function (el, i) { el.style.setProperty('--fxd', Math.min(i, 11) * 80 + 'ms'); el.setAttribute('data-fx', 'in'); countUp(el); });
      }); });
    }
    function settle() {
      moT = 0; track();
      var mk = D.getElementById('fx-marker'); if (!mk) return;
      var key = mk.getAttribute('data-page') + '|' + mk.getAttribute('data-lang');
      if (key !== lastKey) { var first = lastKey === null; lastKey = key; if (!first) cascade(); else { sweep.classList.add('go'); } }
      onScroll();
    }
    new MutationObserver(function () { if (!moT) moT = setTimeout(settle, 90); }).observe(D.body, { childList: true, subtree: true });

    window.__masaarFx = { kick: function () { if (!moT) moT = setTimeout(settle, 30); } };
    settle();
  } catch (e) { if (window.console) console.warn('masaar fx disabled:', e); }
})();
"""


def inject(page: int | str, lang: str) -> None:
    st.markdown(f'<i id="fx-marker" data-page="{page}" data-lang="{lang}" style="display:none"></i>', unsafe_allow_html=True)
    st.html(f"<script>{FX_JS}</script>", unsafe_allow_javascript=True)
