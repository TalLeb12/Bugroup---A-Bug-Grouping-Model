"""
Bugroup - the browser interface for the whole pipeline.

Edit or upload the reports, press Run, and watch them go through the five stages.
The results of every stage are shown in tabs, with the final list ranked by urgency.
It runs exactly the same stages as run_pipeline.py (and uses its code).

Needs Streamlit once:   pip install streamlit
Start it from the Project folder, with either of:
    streamlit run pipeline_ui.py
    python run_pipeline.py --ui
"""
from datetime import datetime

import pandas as pd
import streamlit as st

import run_pipeline as rp

st.set_page_config(page_title="Bugroup", page_icon="🐞", layout="wide")

COLORS = {"very_high": "#b42318", "high": "#d92d20", "medium": "#dc6803", "low": "#039855"}
st.markdown("""
<style>
.badge {display:inline-block; padding:2px 10px; border-radius:999px; color:white; font-weight:600;
        font-size:0.85rem; margin-right:8px}
.rc-title {font-size:1.15rem; font-weight:700}
.muted {color:#667085; font-size:0.9rem}
div[data-testid="stMetricValue"] {font-size:1.8rem}
</style>""", unsafe_allow_html=True)


def badge(level, text=None):
    return f'<span class="badge" style="background:{COLORS.get(level, "#667085")}">' \
           f'{text or rp.NAMES.get(level, level)}</span>'


# ====================================================================== sidebar: settings
with st.sidebar:
    st.title("🐞 Bugroup")
    st.caption("Player reports → prioritized root causes")

    games = rp.trained_games() if rp.stage_dir(3).is_dir() else []
    game_names = sorted({g["game"] for g in games})
    game = st.selectbox("Game (Stage 3 is trained per game)", game_names or ["- none trained -"])
    backend = st.selectbox("LLM for stages 1–3", ["each stage's config.py", "ollama", "claude", "openai"])
    keep = st.checkbox("Add to the existing bugs and root causes",
                       help="Off: every run starts fresh. On: new reports are merged into what is already there.")
    options = {"file": rp.REPORT_FILE, "game": game if game_names else None,
               "backend": None if backend.startswith("each") else backend, "keep": keep}

    with st.expander("Setup check", expanded=False):
        checks = rp.check_setup(options)
        for c in checks:
            st.markdown(f"{'✅' if c['ok'] else '❌'} {c['what']}")
            if not c["ok"]:
                st.caption(f"→ {c['fix']}")
        if st.button("Train the quick models that are missing"):
            with st.spinner("Training…"):
                rp.setup_quick_models(say=st.write)
            st.rerun()


# ====================================================================== reports
st.header("Reports")
st.caption(f"One report per line. They are saved to **{rp.REPORT_FILE.name}** and run through all five stages.")

if "reports" not in st.session_state:
    st.session_state.reports = rp.REPORT_FILE.read_text(encoding="utf-8") if rp.REPORT_FILE.exists() else ""
uploaded = st.file_uploader("…or upload a .txt file", type=["txt"], label_visibility="collapsed")
if uploaded is not None and st.session_state.get("uploaded_name") != uploaded.name:
    st.session_state.reports = uploaded.getvalue().decode("utf-8", errors="replace")
    st.session_state.uploaded_name = uploaded.name

text = st.text_area("Reports", key="reports", height=220, label_visibility="collapsed")
n_reports = sum(1 for line in text.splitlines() if line.strip())
left, right = st.columns([1, 5])
run = left.button("▶ Run pipeline", type="primary", disabled=n_reports == 0)
right.markdown(f'<span class="muted">{n_reports} reports</span>', unsafe_allow_html=True)


# ====================================================================== running
if run:
    rp.REPORT_FILE.write_text(text.strip() + "\n", encoding="utf-8")
    problems = [c for c in rp.check_setup(options) if not c["ok"]]
    if problems:
        st.error("Not ready yet:\n\n" + "\n".join(f"- **{c['what']}** → `{c['fix']}`" for c in problems))
        st.stop()

    for stage in rp.STAGES:
        n = stage["n"]
        with st.status(f"Stage {n} · {stage['name']} — {stage['what']}…", expanded=False) as status:
            log = st.empty()
            lines = []

            def show(line, lines=lines, log=log):
                lines.append(line)
                log.code("\n".join(lines[-30:]), language=None)

            ok, output = rp.run_stage(n, options, on_line=show)
            if not ok:
                status.update(label=f"Stage {n} · {stage['name']} — failed", state="error", expanded=True)
                st.error(f"Stage {n} failed. Its output is above; run it by hand in Stage{n}/ for details.")
                st.stop()
            status.update(label=f"Stage {n} · {stage['name']} — {rp.stage_summary(n, rp.load_results())}",
                          state="complete")
    st.success("Done. The results are below, and saved in each stage's results/ folder.")


# ====================================================================== results
results = rp.load_results()
if 5 not in results:
    st.info("No results yet: press **Run pipeline**.")
    st.stop()

final = results[5]
st.divider()
st.header("Results")
updated = datetime.fromisoformat(final["updated"]).strftime("%d/%m/%Y %H:%M")
st.caption(f"Game: **{final.get('game') or '-'}** · last run {updated}")

triage = results.get(1, [])
cols = st.columns(5)
cols[0].metric("Reports", len(triage))
cols[1].metric("Accepted", sum(r["decision"] == "accepted" for r in triage))
cols[2].metric("Bugs", len(final["bugs"]))
cols[3].metric("Root causes", len(final["root_causes"]))
cols[4].metric("Unknown", len(final["unknown"]))

tabs = st.tabs(["⭐ Final list", "1 · Triage", "2 · Bugs", "3 · Root causes", "4 · Severity", "5 · Urgency"])


def bug_table(bugs, columns):
    names = {"bug_id": "Bug", "title": "Title", "location": "Location", "report_count": "Reports",
             "severity": "Severity", "severity_confidence": "Confidence", "urgency": "Urgency",
             "urgency_level": "Level", "confidence": "Link confidence", "evidence": "Evidence",
             "needs_review": "Check"}
    df = pd.DataFrame(bugs)[columns].rename(columns=names)
    for col in ("Severity", "Level"):
        if col in df:
            df[col] = df[col].map(lambda v: rp.NAMES.get(v, v))
    st.dataframe(df, hide_index=True, width="stretch")


# ---- the final list
with tabs[0]:
    causes = final["root_causes"]
    st.caption("Every root cause, most urgent first, with all its bugs underneath. Each link has a "
               "confidence level: approve or reject it before acting.")
    if not causes:
        st.info("No root causes yet.")
    for i, c in enumerate(causes, 1):
        with st.container(border=True):
            urgency = badge(c["urgency_level"], f"{rp.NAMES[c['urgency_level']]} · {c['urgency']:.1f}")
            alone = ' <span class="muted">· only one bug so far</span>' if c["bug_count"] == 1 else ""
            st.markdown(f'{urgency}<span class="rc-title">{i}. {c["name"]}</span> '
                        f'<span class="muted">{c["rc_id"]}</span>{alone}', unsafe_allow_html=True)
            n_bugs = f"{c['bug_count']} bug{'s' if c['bug_count'] != 1 else ''}"
            n_reports = f"{c['report_count']} report{'s' if c['report_count'] != 1 else ''}"
            st.markdown(f'<span class="muted">Severity</span> {badge(c["severity"])}'
                        f'<span class="muted">{n_bugs} · {n_reports} · '
                        f'confidence {c["confidence"]} · {c["system"]}</span>', unsafe_allow_html=True)
            st.caption(c["description"])
            bug_table(c["bugs"], ["urgency", "severity", "bug_id", "title", "report_count"])
    if final["unknown"]:
        with st.container(border=True):
            st.markdown('<span class="badge" style="background:#667085">?</span>'
                        '<span class="rc-title">Unknown root cause</span>', unsafe_allow_html=True)
            st.caption("The reports say too little to link these bugs to a root cause.")
            bug_table(final["unknown"], ["urgency", "severity", "bug_id", "title", "report_count"])

# ---- stage 1
with tabs[1]:
    icons = {"accepted": "✅ accepted", "rejected": "🚫 rejected", "review": "🔍 review"}
    df = pd.DataFrame(triage)
    if not df.empty:
        df["decision"] = df["decision"].map(icons)
        st.dataframe(df[["decision", "report", "reason", "confidence"]]
                     .rename(columns=str.capitalize), hide_index=True, width="stretch")

# ---- stage 2
with tabs[2]:
    st.caption("Reports that say the same thing in other words are merged into one bug.")
    if 2 in results:
        bugs = sorted(results[2]["bugs"], key=lambda b: -b["report_count"])
        bug_table(bugs, ["bug_id", "title", "location", "report_count", "needs_review"])
        for b in bugs:
            if b["report_count"] > 1:
                with st.expander(f"{b['bug_id']} · {b['title']} — {b['report_count']} reports"):
                    for r in b["reports"]:
                        st.markdown(f"- {r['report']}")

# ---- stage 3
with tabs[3]:
    if 3 in results:
        for c in results[3]["root_causes"]:
            with st.expander(f"{c['rc_id']} · {c['name']} — {c['bug_count']} bugs · confidence {c['confidence']}",
                             expanded=c["bug_count"] >= 2):
                st.caption(f"{c['system']} · {c['description']}")
                bug_table(c["bugs"], ["bug_id", "title", "confidence", "evidence"])
        if results[3]["unknown"]:
            st.subheader("Unknown")
            st.dataframe(pd.DataFrame(results[3]["unknown"])[["bug_id", "title", "reason"]],
                         hide_index=True, width="stretch")

# ---- stage 4
with tabs[4]:
    if 4 in results:
        st.caption("A root cause's severity is the average of its bugs' severities (report counts do not count here).")
        rcs = pd.DataFrame([{"Root cause": f"{c['rc_id']} {c['name']}", "Severity": rp.NAMES[c["severity"]],
                             "Score": c["severity_score"], "Highest bug": rp.NAMES[c["highest_bug_severity"]],
                             "Bugs": c["bug_count"]} for c in results[4]["root_causes"]])
        st.dataframe(rcs, hide_index=True, width="stretch")
        bug_table(results[4]["bugs"], ["bug_id", "title", "severity", "severity_confidence"])

# ---- stage 5
with tabs[5]:
    settings = final["settings"]
    st.caption(f"Urgency = α·S + β·log2(1 + N), with α = {settings['alpha']}, β = {settings['beta']}; "
               f"a root cause = {settings['rc_aggregation']} of its bugs"
               + ("" if settings["calibrated"] else " (not calibrated yet)") + ".")
    bug_table(final["bugs"], ["urgency", "urgency_level", "severity", "bug_id", "title", "report_count"])
