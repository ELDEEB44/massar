# Design: the "Route" identity

The app is about a route (skills -> jobs -> practice -> a better profile), so the interface is a route: a line with stops, and a marker that says *you are here*.

## Tokens (`masaar/theme.py`)
| Token | Value | Use |
|---|---|---|
| ink | `#15171C` | text, borders, primary buttons, the dark top bar |
| paper | `#F2F1ED` | page background (with a faint dot grid) |
| card | `#FCFCFA` | cards and panels |
| tangerine | `#FF5A1F` | "you" and the next action (current step, selected state, meter fill); ink text on it, not white |
| saffron / violet / jade / teal | `#FFB400` `#6B4EFF` `#12A07A` `#4CC3D6` | job families (Data, ML and AI, Software, Business) |
| ember text / jade text | `#B93A0A` / `#0B6B4E` | readable text for "gap" and "have" on their tints |

Fonts: Bricolage Grotesque (headings and numbers), Instrument Sans (body), Cairo (Arabic).

## Rules
- Colour never carries meaning alone: every state also has a word, a shape or a mark (check mark, plus sign, dashed border).
- Text on a tint uses the darker text colour; contrast was checked, not assumed.
- Cards are solid with a 1.5 px ink or hairline border; the selected card gets a hard offset shadow, not a blur.
- Everything clickable is a real button (the job rows use an invisible overlay button so keyboard and screen readers work).
- Phone (<= 900 px): the detail panel moves above the job list and the page scrolls to it after a tap; the rail shrinks to four dots.
- Arabic: the page is mirrored with `direction: rtl`; English data (job titles, skills) is isolated so punctuation does not jump.

## Where things are
- `masaar/theme.py` - tokens, widget skin, Career Hub component CSS, `frame_html()` for the report frames.
- `app.py` (`CSS`, `RTL_CSS`) - the page CSS for the interview, report, dashboard and how-it-works pages.
- `masaar/career_ui.py` - the Career Hub layout (no model logic).
- `.streamlit/config.toml` - the Streamlit theme colours.
