import numpy as np
import pandas as pd
import streamlit as st
import google.generativeai as genai
from helpers import load_laps, load_results, full_name

st.set_page_config(page_title="Historical Compare & Simulator", layout="wide")
st.title("Historical Comparison & Pit-Strategy Simulator")

laps = load_laps()
results = load_results()
clean = laps[laps['LapTimeSeconds'] > 60]

# ---------------- Gemini setup (optional) ----------------
GEMINI_SETUP_ERROR = None
try:
    genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
    _model = genai.GenerativeModel("gemini-flash-latest")
except Exception as e:
    _model = None
    GEMINI_SETUP_ERROR = f"Setup problem (likely our side, e.g. missing GEMINI_API_KEY in secrets): {e}"


@st.cache_data(show_spinner=False, ttl=60 * 60 * 24)
def _cached_generate(prompt):
    # failures raise, and Streamlit never caches exceptions, so only successes are reused
    return _model.generate_content(prompt).text.strip()


def ai_insight(prompt):
    """Returns (text, error_detail). error_detail explains WHY it failed so it can be diagnosed."""
    if _model is None:
        return None, GEMINI_SETUP_ERROR
    try:
        return _cached_generate(prompt), None
    except Exception as e:
        msg = str(e)
        low = msg.lower()
        if "429" in msg or "quota" in low or "exhausted" in low:
            reason = "Gemini side: daily free-tier quota used up (resets daily)."
        elif "404" in msg or "not found" in low:
            reason = "Our side: the model name is no longer available — update it in the code."
        elif "api key" in low or "permission" in low or "403" in msg or "401" in msg:
            reason = "Our side: the API key is invalid, revoked, or not allowed."
        else:
            reason = "Unclear — see the raw error."
        return None, f"{reason}\n\nRaw error: {msg[:400]}"


def block(code, year=None, race=None):
    r = results[results['Driver'] == code]
    lp = clean[clean['Driver'] == code]
    if year is not None:
        r, lp = r[r['Year'] == year], lp[lp['Year'] == year]
    if race is not None:
        r, lp = r[r['Race'] == race], lp[lp['Race'] == race]
    return {
        "avg_lap": lp['LapTimeSeconds'].mean() if len(lp) else None,
        "cv": (lp['LapTimeSeconds'].std() / lp['LapTimeSeconds'].mean()) if len(lp) > 1 else None,
        "laps": len(lp),
        "wins": int((r['Position'] == 1).sum()),
        "podiums": int((r['Position'] <= 3).sum()),
        "avg_finish": r['Position'].mean() if len(r) else None,
        "avg_quali": r['QualifyingPosition'].mean() if len(r) else None,
        "points": float(r['Points'].sum()),
        "tires": (lp[lp['Compound'].notna() & (lp['Compound'] != 'UNKNOWN')]['Compound']
                  .value_counts(normalize=True).mul(100).round(1)),
    }


def fmt(v, pattern):
    return pattern.format(v) if v is not None and not pd.isna(v) else "n/a"


# ================= COMPARISON =================
st.header("Compare any two drivers")
with st.expander("What do these metrics mean?"):
    st.markdown("""
- **Avg Lap (s)** — average clean lap time. Lower = faster. Only a fair comparison *at the same race*; across a season it mixes slow tracks (Monaco) with fast ones (Monza).
- **Consistency (CV)** — how much lap times vary relative to the average. Lower = steadier. Fairer across contexts because it's relative.
- **Clean Laps** — how many valid laps the averages are built on.
- **Wins / Podiums** — 1st place / top-3 finishes in the chosen scope.
- **Avg Finish / Avg Quali** — average finishing / qualifying position. Lower = better.
- **Points** — championship points scored in the chosen scope.
""")

mode = st.radio("Comparison scope", ["Across a season", "A single specific race"], horizontal=True)

c1, c2 = st.columns(2)
y1 = c1.selectbox("Year A", sorted(laps['Year'].unique()), key="y1")
d1 = c1.selectbox("Driver A", sorted(laps[laps['Year'] == y1]['Driver'].unique()), format_func=full_name, key="dA")
y2 = c2.selectbox("Year B", sorted(laps['Year'].unique()), key="y2")
d2 = c2.selectbox("Driver B", sorted(laps[laps['Year'] == y2]['Driver'].unique()), format_func=full_name, key="dB")

race_sel = None
if mode == "A single specific race":
    common = sorted(set(laps[laps['Year'] == y1]['Race']) & set(laps[laps['Year'] == y2]['Race']))
    if common:
        race_sel = st.selectbox("Race", common, key="race_sel")
    else:
        st.warning("Those two seasons have no race in common. Pick years that share a Grand Prix.")

if st.button("Compare", type="primary"):
    st.session_state.cmp = {"d1": d1, "y1": y1, "d2": d2, "y2": y2, "race": race_sel}
    st.session_state.insight = None

current = {"d1": d1, "y1": y1, "d2": d2, "y2": y2, "race": race_sel}
if st.session_state.get("cmp") and st.session_state.cmp != current:
    st.caption("Selections changed — press Compare to update the results.")

if st.session_state.get("cmp"):
    cmp = st.session_state.cmp
    d1, y1, d2, y2, race_sel = cmp["d1"], cmp["y1"], cmp["d2"], cmp["y2"], cmp["race"]
    b1, b2 = block(d1, year=y1, race=race_sel), block(d2, year=y2, race=race_sel)
    scope_txt = f"{race_sel} ({y1} vs {y2})" if race_sel else f"{y1} season vs {y2} season"
    st.subheader(f"{full_name(d1)} vs {full_name(d2)} — {scope_txt}")

    def col_values(b):
        return [fmt(b['avg_lap'], "{:.2f}"), fmt(b['cv'], "{:.4f}"), f"{b['laps']:,}",
                b['wins'], b['podiums'], fmt(b['avg_finish'], "{:.1f}"),
                fmt(b['avg_quali'], "{:.1f}"), f"{b['points']:.0f}"]

    metrics = ["Avg Lap (s)", "Consistency (CV)", "Clean Laps", "Wins", "Podiums", "Avg Finish", "Avg Quali", "Points"]
    comp = pd.DataFrame({"Metric": metrics, full_name(d1): col_values(b1), full_name(d2): col_values(b2)})
    st.dataframe(comp, use_container_width=True, hide_index=True)

    t1, t2 = st.columns(2)
    for col, code, b in [(t1, d1, b1), (t2, d2, b2)]:
        t = b['tires'][b['tires'] >= 0.5]
        col.markdown(f"**{full_name(code)} tires:** " + (" · ".join(f"{k} {v}%" for k, v in t.items()) or "n/a"))

    # ---- AI insight with fairness check ----
    st.markdown("---")
    different_seasons = (not race_sel) and (y1 != y2)
    fairness = ("These are DIFFERENT seasons (different cars, rules and rivals), so raw lap time is not "
                "directly comparable. Say this clearly." if different_seasons else "")
    prompt = f"""You are an F1 analyst writing for a casual fan. In 3-4 sentences, compare these two drivers.
Scope: {scope_txt}
Metrics: {metrics}
{full_name(d1)}: {comp[full_name(d1)].tolist()}
{full_name(d2)}: {comp[full_name(d2)].tolist()}
{fairness}
Use the numbers. Do not invent anything not given. If any comparison is unfair, explain why."""
    if st.button("Generate AI insight", help="Uses one of the app's limited daily AI requests. "
                                             "Repeating the same comparison is free."):
        with st.spinner("Writing insight..."):
            st.session_state.insight = ai_insight(prompt)

    if different_seasons and not st.session_state.get("insight"):
        st.caption("Heads up: these are two different seasons, so raw lap time isn't a fair comparison.")

    if st.session_state.get("insight"):
        insight, err = st.session_state.insight
    else:
        insight, err = None, None

    if insight:
        st.markdown(f"**Insight:** {insight}")
    elif err:
        if different_seasons:
            st.info("Insight unavailable right now. Keep in mind: these are two different seasons, so raw lap "
                    "time isn't a fair comparison — focus on consistency, finishing positions and wins instead.")
        else:
            st.info("AI insight is unavailable right now — the table above still tells the story.")
        with st.expander("Why did the insight fail? (technical details)"):
            st.code(err or "No error detail captured.")


# ================= SIMULATOR =================
st.markdown("---")
st.header("Pit-Strategy Pace Simulator")
st.caption("Uses a driver's real lap times from one race to estimate how each tire's pace changed as it aged, "
           "then projects 'what if' stint lengths and compound choices. It's a pace estimate: it includes "
           "fuel burn and ignores traffic, rivals and safety cars. It is NOT a finishing time or position.")

sy = st.selectbox("Year", sorted(laps['Year'].unique()), key="sy")
sr = st.selectbox("Race", sorted(laps[laps['Year'] == sy]['Race'].unique()), key="sr")
sd = st.selectbox("Driver", sorted(laps[(laps['Year'] == sy) & (laps['Race'] == sr)]['Driver'].unique()),
                  format_func=full_name, key="sd")

sub = clean[(clean['Year'] == sy) & (clean['Race'] == sr) & (clean['Driver'] == sd)]
sub = sub[sub['TyreLife'].notna()].sort_values('TyreLife')

if len(sub) > 5:
    slopes = {}
    st.markdown("**How each compound's lap time changed per lap of tire age, in this race:**")
    for comp_name in sub['Compound'].dropna().unique():
        cc = sub[sub['Compound'] == comp_name]
        if len(cc) > 3 and cc['TyreLife'].nunique() > 1:
            slope = np.polyfit(cc['TyreLife'].values, cc['LapTimeSeconds'].values, 1)[0]
            slopes[comp_name] = slope
            trend = "slower" if slope > 0 else "faster"
            st.write(f"- {comp_name}: **{slope:+.3f} s per lap** (got {trend} as the stint went on)")
    st.caption("Negative = lap times dropped as the stint went on. That's usually the car getting lighter as "
               "fuel burns off, which can outweigh tire wear early in a race.")

    if slopes:
        st.markdown("**What if they stayed out longer?**")
        comp_choice = st.selectbox("Compound", list(slopes.keys()), key="simcomp")
        extra = st.slider("Extra laps on this compound", 1, 20, 5, key="simextra")
        change = slopes[comp_choice] * extra
        verdict = "slower" if change > 0 else "faster"
        st.write(f"Over those **{extra} extra laps** on **{comp_choice}**, the trend says each lap would add up to "
                 f"about **{abs(change):.1f} s {verdict}** in total than at the start of that window.")

        if len(slopes) >= 2:
            st.markdown("**Which compound holds up better over the same stint?**")
            names = list(slopes.keys())
            k1, k2 = st.columns(2)
            cmpA = k1.selectbox("Compound A", names, index=0, key="cmpA")
            cmpB = k2.selectbox("Compound B", names, index=1, key="cmpB")
            stint_len = st.slider("Stint length (laps)", 5, 40, 20, key="stintlen")
            totA, totB = slopes[cmpA] * stint_len, slopes[cmpB] * stint_len
            st.write(f"Over **{stint_len} laps**, the pace trend adds up to **{totA:+.1f} s** on {cmpA} and "
                     f"**{totB:+.1f} s** on {cmpB}. (Negative = getting quicker; lower is better.)")
            diff = totA - totB
            if abs(diff) < 0.5:
                st.success("Essentially level over this stint length.")
            else:
                better = cmpB if diff > 0 else cmpA
                st.success(f"**{better}** comes out about **{abs(diff):.1f} s** ahead over this stint, on pace trend alone.")
            st.caption("This compares how each tire's pace *trend* behaved in this race — not total race time.")
    else:
        st.warning("Not enough laps per compound in this race to estimate a trend.")
else:
    st.warning("Not enough clean laps with tire-age data for this driver in this race.")
