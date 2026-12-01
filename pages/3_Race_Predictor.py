import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from helpers import BASE_DIR, full_name

st.set_page_config(page_title="Race Predictor", layout="wide")
st.title("Race Predictor")
st.caption("Pick a driver and a Grand Prix, enter where they start, and the model estimates where they're "
           "likely to finish, plus their chance of winning or reaching the podium. It learns from each "
           "driver's past qualifying-to-finish record and how much each circuit tends to shuffle the order. "
           "Trained on 2018–2026 results. An estimate, not a guarantee.")

MODELS = os.path.join(BASE_DIR, 'models')


@st.cache_resource
def load_models():
    return {
        'win': joblib.load(os.path.join(MODELS, 'win_model.pkl')),
        'podium': joblib.load(os.path.join(MODELS, 'podium_model.pkl')),
        'position': joblib.load(os.path.join(MODELS, 'position_model.pkl')),
        'cols': joblib.load(os.path.join(MODELS, 'model_columns.pkl')),
        'driver_hist': pd.read_pickle(os.path.join(MODELS, 'driver_history.pkl')),
        'circuit_hist': pd.read_pickle(os.path.join(MODELS, 'circuit_history.pkl')),
    }


def load_stats():
    path = os.path.join(MODELS, 'model_stats.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


try:
    M = load_models()
except Exception as e:
    st.error("The prediction models couldn't be loaded, so this page can't run right now.")
    with st.expander("Technical details (for fixing it)"):
        st.write("Looking for models in:", MODELS)
        if os.path.isdir(MODELS):
            st.write("Files found there:", sorted(os.listdir(MODELS)))
        else:
            st.write("That folder does not exist here. The 'models' folder must sit in the same folder as app.py.")
        try:
            import sklearn
            st.write("scikit-learn version installed here:", sklearn.__version__)
        except Exception:
            st.write("scikit-learn is NOT installed here. Add it to requirements.txt.")
        st.write("Error:", f"{type(e).__name__}: {e}")
    st.stop()

stats = load_stats()
driver_hist, circuit_hist = M['driver_hist'], M['circuit_hist']

c1, c2 = st.columns(2)
drv = c1.selectbox("Driver", sorted(driver_hist['Driver'].unique()), format_func=full_name)
gp = c2.selectbox("Grand Prix", sorted(circuit_hist['Race'].unique()))
c3, c4 = st.columns(2)
quali = c3.number_input("Qualifying position", min_value=1, max_value=22, value=3)
grid = c4.number_input("Grid position (after any penalties)", min_value=1, max_value=22, value=3)

with st.expander("Optional conditions (coming soon)"):
    st.caption("Weather and safety-car inputs need data that hasn't been pulled yet. These are placeholders "
               "and are NOT used by the model.")
    st.selectbox("Weather", ["(not yet used)", "Dry", "Wet"], disabled=True)
    st.selectbox("Safety car likely?", ["(not yet used)", "No", "Yes"], disabled=True)


def percentile_range(preds, lo_pct, hi_pct):
    lo = int(np.clip(np.floor(np.percentile(preds, lo_pct)), 1, 22))
    hi = int(np.clip(np.ceil(np.percentile(preds, hi_pct)), 1, 22))
    return lo, hi


if st.button("Predict", type="primary"):
    dh = driver_hist[driver_hist['Driver'] == drv].iloc[0]
    ch = circuit_hist[circuit_hist['Race'] == gp].iloc[0]
    row = pd.DataFrame([{
        'QualifyingPosition': quali,
        'GridPosition': grid,
        'avg_grid_to_finish': float(dh['avg_grid_to_finish']),
        'avg_finish': float(dh['avg_finish']),
        'circuit_volatility': float(ch['circuit_volatility']),
    }])[M['cols']]

    win_p = M['win'].predict_proba(row)[0][1]
    pod_p = M['podium'].predict_proba(row)[0][1]
    preds = np.array([t.predict(row.values)[0] for t in M['position'].estimators_])
    best = int(np.clip(round(float(np.median(preds))), 1, 22))
    lo50, hi50 = percentile_range(preds, 25, 75)
    lo80, hi80 = percentile_range(preds, 10, 90)
    if lo50 == hi50:
        lo50, hi50 = max(1, best - 1), min(22, best + 1)

    def pct(p):
        return "<1%" if p < 0.01 else f"{p*100:.0f}%"

    st.markdown("---")
    st.subheader(f"{full_name(drv)} at the {gp}, starting P{int(grid)}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Most likely finish", f"P{best}")
    m2.metric("50/50 range", f"P{lo50} – P{hi50}")
    m3.metric("Win chance", pct(win_p))
    m4.metric("Podium chance", pct(pod_p))
    st.caption(f"Wider range (about 4 in 5 likely): P{lo80} – P{hi80}")

    g2f = float(dh['avg_grid_to_finish'])
    if abs(g2f) < 0.15:
        tendency = "usually finishes right around where they start"
    elif g2f > 0:
        tendency = f"usually gains about {g2f:.1f} places from where they start"
    else:
        tendency = f"usually loses about {abs(g2f):.1f} places from where they start"
    vol = float(ch['circuit_volatility'])
    st.markdown(
        f"**Why:** {full_name(drv)} {tendency} (average finish P{dh['avg_finish']:.1f} across "
        f"{int(dh['races'])} races in the data). At the **{gp}**, drivers typically move about **{vol:.1f}** "
        f"places between the start and the finish, so a P{int(grid)} start there is "
        f"{'fairly locked in' if vol < 2.5 else 'quite open to change'}."
    )

    with st.expander("How accurate is this?"):
        if stats:
            beats = stats['position_mae'] < stats['baseline_mae']
            st.markdown(
                f"Tested on the **{stats['test_seasons']}** races, which the model never saw while learning:\n\n"
                f"- **Most likely finish** was off by **{stats['position_mae']} places** on average. "
                f"For comparison, simply guessing *'they'll finish where they started'* was off by "
                f"**{stats['baseline_mae']} places**."
                + (" The model does better than that simple guess." if beats else
                   " So for the exact position, the model is about as good as that simple guess — "
                   "its real value is the range and the chances below.") +
                f"\n- The **50/50 range** contained the real result **{stats['range50_coverage']*100:.0f}%** of the time; "
                f"the **wider range** contained it **{stats['range80_coverage']*100:.0f}%** of the time."
            )
            st.markdown("**Do the win and podium chances match reality?** Average predicted chance vs what "
                        "actually happened, by starting position:")
            cal = pd.DataFrame(stats['calibration']).rename(columns={
                'Start': 'Starting position', 'races': 'Starts',
                'predicted_win_pct': 'Predicted win %', 'actual_win_pct': 'Actual win %',
                'predicted_podium_pct': 'Predicted podium %', 'actual_podium_pct': 'Actual podium %'})
            st.dataframe(cal, use_container_width=True, hide_index=True)
        st.caption("What it can't see yet: this season's car pace, weather, safety cars, crashes, or "
                   "mechanical failures. Those are the main reasons real results land outside the range.")

st.markdown("---")
st.header("Typical Pit Windows by Compound")
try:
    with open(os.path.join(MODELS, 'pit_windows.json')) as f:
        windows = json.load(f)
    st.table(pd.DataFrame(list(windows.items()), columns=['Compound', 'Pit by roughly this tire age (laps)']))
    st.caption("The last tire age at which each compound was still within about 1 second of its best pace, "
               "averaged across all races. A general guide, not a race-specific call.")
except Exception:
    st.info("Pit windows not available yet. Run the training notebook.")
