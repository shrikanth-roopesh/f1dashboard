import os
import base64
import pandas as pd
import streamlit as st
from helpers import (load_laps, load_results, full_name, current_team,
                     find_team_image, find_driver_photo, list_images)

st.set_page_config(page_title="Current Grid", layout="wide")
st.title("Current Grid — Driver Comparison (2026)")

laps = load_laps()
results = load_results()

WDC = {"HAM": 7, "VER": 4, "ALO": 2, "NOR": 1}
CARD_HEIGHT = 170   # every card is exactly this tall, image or not -> grid stays aligned
PER_ROW = 4


def name_of(code):
    return full_name(code)


@st.cache_data
def image_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


# ---- Build the 2026 grid from the LAPS table (its team names match the image map) ----
g = laps[laps['Year'] == 2026][['Driver', 'Team']].dropna()
grid = (g.groupby('Driver')['Team']
         .agg(lambda s: s.value_counts().index[0])   # main team if a driver raced for two
         .reset_index())
grid['CurrentTeam'] = grid['Team'].apply(current_team)

# order like a grid: by 2025 championship points; rookies / new entries go last
pts_2025 = results[results['Year'] == 2025].groupby('Driver')['Points'].sum()
grid['pts2025'] = grid['Driver'].map(pts_2025).fillna(-1)
grid = grid.sort_values(['pts2025', 'Driver'], ascending=[False, True]).reset_index(drop=True)


def career_stats(code):
    r = results[results['Driver'] == code]
    lp = laps[(laps['Driver'] == code) & (laps['LapTimeSeconds'] > 60)]
    return {
        "wins": int((r['Position'] == 1).sum()),
        "podiums": int((r['Position'] <= 3).sum()),
        "poles": int((r['QualifyingPosition'] == 1).sum()),
        "points": float(r['Points'].sum()),
        "teams": sorted(r['Team'].dropna().unique().tolist()),
        "years": sorted(r['Year'].dropna().unique().tolist()),
        "avg_finish": r['Position'].mean() if len(r) else None,
        "avg_lap": lp['LapTimeSeconds'].mean() if len(lp) else None,
        "laps": len(lp),
        "tires": (lp[lp['Compound'].notna() & (lp['Compound'] != 'UNKNOWN')]['Compound']
                  .value_counts(normalize=True).mul(100).round(1)),
    }


def profile_block(code):
    s = career_stats(code)
    photo = find_driver_photo(code)
    if photo:
        st.image(photo, width=160)
    st.markdown(f"### {name_of(code)}")
    lines = []
    if code in WDC:
        lines.append(f"**World Championships:** {WDC[code]}")
    lines.append(f"**Wins:** {s['wins']} · **Podiums:** {s['podiums']} · **Poles:** {s['poles']}")
    lines.append(f"**Points (2018–2026 data):** {s['points']:.0f}")
    if s['years']:
        lines.append(f"**Seasons in data:** {min(s['years'])}–{max(s['years'])}")
    if s['teams']:
        lines.append(f"**Teams:** {', '.join(s['teams'])}")
    st.markdown("\n\n".join(lines))
    return s


@st.dialog("Driver Profile")
def profile_dialog(code):
    profile_block(code)
    st.info("Close this window and click a second driver to compare them head-to-head.")


@st.dialog("Head-to-Head", width="large")
def compare_dialog(d1, d2):
    c1, c2 = st.columns(2)
    with c1:
        s1 = profile_block(d1)
    with c2:
        s2 = profile_block(d2)
    st.markdown("---")
    fmt = lambda v, f: (f.format(v) if v is not None else "n/a")
    table = pd.DataFrame({
        "Metric": ["Wins", "Podiums", "Poles", "Points", "Avg finish", "Avg lap (s)", "Clean laps"],
        name_of(d1): [s1['wins'], s1['podiums'], s1['poles'], f"{s1['points']:.0f}",
                      fmt(s1['avg_finish'], "P{:.1f}"), fmt(s1['avg_lap'], "{:.2f}"), f"{s1['laps']:,}"],
        name_of(d2): [s2['wins'], s2['podiums'], s2['poles'], f"{s2['points']:.0f}",
                      fmt(s2['avg_finish'], "P{:.1f}"), fmt(s2['avg_lap'], "{:.2f}"), f"{s2['laps']:,}"],
    })
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.caption("All figures cover 2018–2026 only. Avg lap time mixes many different tracks, so treat it as rough.")
    st.markdown("**Tire usage (share of laps)**")
    for code, s in [(d1, s1), (d2, s2)]:
        t = s['tires'][s['tires'] >= 0.5]
        st.markdown(f"*{name_of(code)}:* " + (" · ".join(f"{k} {v}%" for k, v in t.items()) or "n/a"))


# ---- selection state, updated in callbacks BEFORE the page redraws ----
if 'sel' not in st.session_state:
    st.session_state.sel = []
if 'open_dialog' not in st.session_state:
    st.session_state.open_dialog = None


def on_driver_click(code):
    sel = st.session_state.sel
    if code in sel:
        sel.remove(code)
        st.session_state.open_dialog = None
        return
    if len(sel) >= 2:
        st.session_state.sel = [code]          # third click starts a fresh selection
    else:
        sel.append(code)
    st.session_state.open_dialog = 'profile' if len(st.session_state.sel) == 1 else 'compare'


def on_clear():
    st.session_state.sel = []
    st.session_state.open_dialog = None


# ---- status bar: always tells the user where they are ----
sel = st.session_state.sel
if len(sel) == 0:
    st.info("Click any driver's name to see their profile. Pick a second driver to compare the two.")
elif len(sel) == 1:
    b1, b2, b3 = st.columns([4, 1, 1])
    b1.success(f"**{name_of(sel[0])}** selected. Now click a second driver to compare head-to-head.")
    if b2.button("View profile", use_container_width=True):
        profile_dialog(sel[0])
    b3.button("Clear", use_container_width=True, on_click=on_clear)
else:
    b1, b2, b3 = st.columns([4, 1, 1])
    b1.success(f"Comparing **{name_of(sel[0])}** vs **{name_of(sel[1])}**. Click any other driver to start a new comparison.")
    if b2.button("View comparison", use_container_width=True):
        compare_dialog(sel[0], sel[1])
    b3.button("Clear", use_container_width=True, on_click=on_clear)

# open the dialog requested by the last click (only once, so closing it doesn't reopen it)
if st.session_state.open_dialog == 'profile' and len(sel) == 1:
    st.session_state.open_dialog = None
    profile_dialog(sel[0])
elif st.session_state.open_dialog == 'compare' and len(sel) == 2:
    st.session_state.open_dialog = None
    compare_dialog(sel[0], sel[1])

st.caption("Ordered like a starting grid by 2025 championship points (rookies and new entries last).")


missing_images = set()


def car_card(position, team):
    path = find_team_image(team)
    if path:
        inner = (f'<img src="data:image/png;base64,{image_b64(path)}" '
                 f'style="height:100%;max-width:100%;object-fit:contain;">')
    else:
        missing_images.add(team)
        inner = f'<span style="color:#777;font-size:13px;">{team}</span>'
    st.markdown(
        f'''<div style="height:{CARD_HEIGHT}px;background:#151515;border:1px solid #2a2a2a;border-radius:10px;
                    display:flex;align-items:center;justify-content:center;position:relative;
                    padding:10px 0;margin-bottom:6px;overflow:hidden;">
              <span style="position:absolute;top:6px;left:9px;color:#E10600;font-weight:700;font-size:13px;">P{position}</span>
              <span style="position:absolute;bottom:6px;right:9px;color:#888;font-size:11px;">{team}</span>
              {inner}
            </div>''',
        unsafe_allow_html=True,
    )


for start in range(0, len(grid), PER_ROW):
    chunk = grid.iloc[start:start + PER_ROW]
    cols = st.columns(PER_ROW)
    for j in range(PER_ROW):
        with cols[j]:
            if j >= len(chunk):
                continue
            row = chunk.iloc[j]
            code = row['Driver']
            car_card(start + j + 1, row['CurrentTeam'])
            st.button(
                name_of(code),
                key=f"drv_{code}",
                use_container_width=True,
                type="primary" if code in sel else "secondary",
                on_click=on_driver_click,
                args=(code,),
            )

# ---- diagnostic: only appears if a car image couldn't be found ----
if missing_images:
    with st.expander("Some car images couldn't be found (click for details)"):
        st.write("Teams without an image:", ", ".join(sorted(missing_images)))
        st.write("Files the app can see in the images folder:", list_images())
        st.caption("Name each file after its team (e.g. 'Red Bull Racing.png' or 'Red_Bull_Racing.png'); "
                   "spaces, underscores and capitals don't matter.")
