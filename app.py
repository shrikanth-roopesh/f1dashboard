import os
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import sqlite3
import google.generativeai as genai
from helpers import load_laps, full_name, BASE_DIR


st.set_page_config(page_title="F1 Race Strategy Intelligence", layout="wide")
st.title("F1 Race Strategy Intelligence")
with st.sidebar:
    st.markdown("### F1 Race Strategy Intelligence")
    st.markdown("A tire strategy decision support tool built on official F1 timing data.")
    st.markdown("**Built with:** Python · FastF1 · pandas · Streamlit")
    st.markdown("---")
    st.markdown("**Shrikanth Roopesh**")
    st.markdown("[LinkedIn](https://linkedin.com/in/shrikanth-roopesh)")
    st.markdown("[GitHub](https://github.com/shrikanth2406/f1-strategy-intelligence)")
    st.markdown("[Portfolio](https://shrikanth-roopesh.netlify.app)")

df = load_laps()

# Adding filters
col1, col2, col3 = st.columns(3)
with col1:
    race = st.selectbox("Race", ["All"] + sorted(df['Race'].unique().tolist()))
with col2:
    driver = st.selectbox("Driver", ["All"] + sorted(df['Driver'].unique().tolist()), format_func=lambda c: c if c == "All" else full_name(c))
with col3:
    compound = st.selectbox("Compound", ["All"] + sorted(df[df['Compound'].notna()]['Compound'].unique().tolist()))

filtered = df.copy()
if race != "All":
    filtered = filtered[filtered['Race'] == race]
if driver != "All":
    filtered = filtered[filtered['Driver'] == driver]
if compound != "All":
    filtered = filtered[filtered['Compound'] == compound]


# KPI Cards
clean = filtered[filtered['LapTimeSeconds'] > 60]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Laps", f"{len(clean):,}")
col2.metric("Races", filtered['Race'].nunique())
col3.metric("Drivers", filtered['Driver'].nunique())
col4.metric("Avg Lap Time", f"{clean['LapTimeSeconds'].mean():.1f}s" if len(clean) else "n/a")

st.markdown("---")

st.subheader("Tire Degradation By Compound")
deg = clean.groupby(['Compound', 'TyreLife'])['LapTimeSeconds'].mean().reset_index()
fig, ax = plt.subplots(figsize=(10, 4))
fig.patch.set_facecolor('#0E0E0E')
ax.set_facecolor('#0E0E0E')
colors = {'SOFT': '#E10600', 'MEDIUM': '#F59E0B', 'HARD': '#2563EB'}
for comp in ['SOFT', 'MEDIUM', 'HARD']:
    subset = deg[deg['Compound'] == comp]
    if len(subset) > 0:
        ax.plot(subset['TyreLife'], subset['LapTimeSeconds'], label=comp, color=colors[comp], linewidth=2)
ax.set_xlabel('Tire Age (laps)', color='white')
ax.set_ylabel('Avg Lap Time (seconds)', color='white')
ax.tick_params(colors='white')
ax.legend()
for spine in ax.spines.values():
    spine.set_color('#444')
st.pyplot(fig)

st.markdown("---")

st.subheader("Driver Consistency Leaderboard")
driver_stats = clean.groupby(['Driver', 'Compound'])['LapTimeSeconds'].agg(['mean', 'std', 'count']).reset_index()
driver_stats.columns = ['Driver', 'Compound', 'Avg Lap', 'Std Dev', 'Laps']
driver_stats['CV'] = (driver_stats['Std Dev'] / driver_stats['Avg Lap']).round(4)
driver_stats['Avg Lap'] = driver_stats['Avg Lap'].round(2)
driver_stats = driver_stats[driver_stats['Laps'] >= 8].sort_values('CV')
leaderboard_display = driver_stats[['Driver', 'Compound', 'Avg Lap', 'CV', 'Laps']].head(15).copy()
leaderboard_display['Driver'] = leaderboard_display['Driver'].apply(full_name)
st.dataframe(
    leaderboard_display,
    use_container_width=True, hide_index=True
)

st.markdown("---")

st.subheader("Stint Length By Compound")
stint_lengths = clean.groupby(['Driver', 'Race', 'Stint', 'Compound']).size().reset_index(name='StintLength')
avg_stint = stint_lengths.groupby('Compound')['StintLength'].mean().reset_index()
avg_stint = avg_stint.sort_values('StintLength')
st.bar_chart(avg_stint, x='Compound', y='StintLength', horizontal=True, color="#E10600")

st.markdown("---")

st.subheader("Pit Stop Count By Driver")
df_sorted = filtered.sort_values(['Driver', 'Race', 'LapNumber'])
df_sorted['StintChange'] = df_sorted.groupby(['Driver', 'Race'])['Stint'].diff().fillna(0) != 0
pit_counts = df_sorted[df_sorted['StintChange']].groupby('Driver').size().reset_index(name='PitStops')
pit_counts = pit_counts.sort_values('PitStops', ascending=False).head(10)
pit_counts['Driver'] = pit_counts['Driver'].apply(full_name)
st.bar_chart(pit_counts, x='Driver', y='PitStops', color="#E10600")


# ─────────────────────────────────────────────────────────────
# Chatbot — Ask The Data
# ─────────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("Ask The Data")
st.caption("Ask a question about the race data for data backed answers.")

# Configure Gemini
genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
model = genai.GenerativeModel("gemini-flash-latest")


def ask_gemini(prompt):
    """Call Gemini and return (text, error_message). On failure, error_message is a
    friendly string and text is None — so the app never shows a raw traceback."""
    try:
        return model.generate_content(prompt).text.strip(), None
    except Exception as e:
        msg = str(e).lower()
        if "429" in msg or "quota" in msg or "exhausted" in msg or "resource" in msg:
            return None, "The AI assistant has hit its daily free limit. The charts and data above still work — please try the chat again later."
        return None, "The AI assistant is temporarily unavailable. The charts and data above still work — please try again shortly."


# Describe the database to the model
SCHEMA = """
Table: laps
Columns:
- Driver (text, 3-letter code like VER, HAM, LEC)
- Team (text)
- LapNumber (integer)
- LapTime (text)
- LapTimeSeconds (float, lap time in seconds)
- Compound (text: SOFT, MEDIUM, HARD, INTERMEDIATE, WET, and older ULTRASOFT/SUPERSOFT/HYPERSOFT)
- TyreLife (integer, laps the tire has done)
- Stint (integer, which stint the lap belongs to)
- Race (text, e.g. Bahrain Grand Prix)
- Year (integer, 2018 to 2026)

Table: results
Columns:
- Driver (text, 3-letter code like VER, HAM, LEC)
- Team (text)
- Year (integer, 2018 to 2026)
- Race (text, e.g. Bahrain Grand Prix)
- QualifyingPosition (float, where the driver QUALIFIED; 1 = pole)
- GridPosition (float, where the driver STARTED the race; can differ from qualifying due to penalties)
- Position (float, where the driver FINISHED; 1 = winner)
- Points (float, championship points scored)
- Status (text, e.g. Finished, +1 Lap, Accident, Engine)

Notes for writing SQL:
- Use 'laps' for lap times, tire compounds, degradation, stints, pit strategy.
- Use 'results' for qualifying position, grid position, finishing position, points, race outcomes.
- QualifyingPosition = qualified; GridPosition = started; Position = finished. Three different things.
- Join 'laps' and 'results' on Driver, Race, Year when a question needs both.
"""

RULES = """
ANALYTICAL GUIDANCE — follow these when writing SQL and answering:
1. Rate over raw count: for "most/best/most often" across drivers with unequal race counts, use a per-race rate or average, not raw COUNT, and add a minimum-sample filter (e.g. HAVING COUNT(*) >= 20).
2. Define subjective metrics: for best/worst/most-consistent, pick and STATE a concrete proxy column; if none fits, say so rather than invent one.
3. Disambiguate 'position' (QualifyingPosition vs GridPosition vs finishing Position) and vague words (pace/speed/performance); pick the likely one, state it.
4. Compare like-for-like; align same races/seasons; JOIN laps+results on Driver+Race+Year when needed.
5. Handle NULLs (WHERE col IS NOT NULL), DNFs (Status), and remember 2026 is a partial season.
6. If the data lacks what's asked (lap-by-lap position, overtakes, laps led, telemetry, top speed, safety cars, penalties, pit durations, finish gaps, weather/temperature, driver bios, engine specs, budgets), say it's not in the dataset and name what is.
7. No weather data exists — refuse 'did it rain' etc. But wet/intermediate TIRE usage is in laps, so lap counts on wet tires ARE answerable.
8. Data is 2018-2026 only; refuse out-of-range years.
9. Rule/definition questions: answer briefly as general knowledge, noting it's not from the data.
10. Map names/nicknames/car numbers to 3-letter uppercase driver codes; account for team renames across seasons.
11. Don't accept false premises; verify and correct politely.
12. For multi-step questions, approximate honestly and state the method/proxy, or explain the partial answer.
13. Never fabricate; if the query returns nothing, say so.
"""

st.caption("Try one of these:")
c1, c2, c3 = st.columns(3)
examples = [
    "Average lap time by compound?",
    "Which driver was fastest?",
    "Most laps on soft tires?"
]
for col, ex in zip([c1, c2, c3], examples):
    if col.button(ex):
        st.session_state.preset_question = ex

question = st.text_input(
    "Your question:",
    value=st.session_state.get("preset_question", ""),
    placeholder="Which driver had the most consistent tire management?"
)

if question:
    with st.spinner("Thinking..."):
        # Step 1: write SQL AND self-check it in ONE call (saves an API request)
        sql_prompt = f"""You are a careful SQL expert. Given this SQLite schema:
{SCHEMA}

{RULES}

Write a single SQLite query to answer this question: "{question}"

Before finalizing, silently double-check your own query against the guidance above. Common mistakes to avoid:
- using raw COUNT where a rate/average with a minimum-sample filter is fairer
- not handling NULLs or DNFs
- using the wrong 'position' column
- answering a naive version instead of the user's real intent
Fix the query if any of these apply, then output the corrected version.

Return ONLY the final SQL query, no explanation, no markdown, no backticks.
If the question cannot be answered from this data, return exactly: CANNOT_ANSWER
"""
        sql_final, err = ask_gemini(sql_prompt)

        if err:
            st.info(err)
        else:
            sql_final = sql_final.replace("```sql", "").replace("```", "").strip()

            if "CANNOT_ANSWER" in sql_final:
                st.warning("I can't answer that from the available race data. Try asking about lap times, tire compounds, drivers, stints, pit strategy, or race/qualifying positions.")
            else:
                try:
                    conn = sqlite3.connect(os.path.join(BASE_DIR, "f1_strategy.db"))
                    result = pd.read_sql_query(sql_final, conn)
                    conn.close()

                    if result.empty:
                        st.warning("The query ran but found no matching data. Try rephrasing your question.")
                    else:
                        explain_prompt = f"""The user asked: "{question}"
The query used was: {sql_final}
The data returned: {result.to_string()}

{RULES}

Explain the answer in 2-3 clear sentences for a casual F1 fan, with specific numbers.
If a non-obvious choice was made (metric, which position, a minimum-sample filter, excluding nulls/DNFs, a proxy, or mapping a name/number to a code), start with ONE line: "Interpreted as: <short sentence>." Skip that line if the question was unambiguous.
Do not make up anything not in the data.
"""
                        answer, eerr = ask_gemini(explain_prompt)
                        if eerr:
                            st.info(eerr)
                        else:
                            st.markdown(f"**Answer:** {answer}")
                            with st.expander("See the data and query"):
                                st.code(sql_final, language="sql")
                                st.dataframe(result, use_container_width=True, hide_index=True)
                except Exception as e:
                    st.error("I couldn't run that query. Try rephrasing your question.")
                    st.caption(f"(Technical detail: {e})")