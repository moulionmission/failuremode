import streamlit as st
import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.generator import generate_dataset, get_failure_labels, SCENARIOS
from engine.survival import run_full_analysis
from engine.plots    import (plot_km_vs_cif, plot_bias_curve,
                              plot_all_causes, plot_covariate_effects,
                              plot_event_breakdown)

st.set_page_config(page_title="FailureMode", page_icon="⚙️",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif&family=Inter:wght@300;400;500;600&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif!important;}
.stApp{background:#FAFAF8!important;}
.block-container{padding:1.5rem 2rem 3rem!important;max-width:1200px!important;}
#MainMenu,footer{visibility:hidden!important;}

.wordmark{font-family:'Instrument Serif',serif!important;font-size:1.5rem;color:#1C1C1A;letter-spacing:-0.3px;}
.tagline{font-size:0.72rem;color:#999;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:1.5rem;display:block;}

.verdict-severe{background:#FDEDEC;border:1px solid #F1948A;border-radius:10px;padding:1rem 1.2rem;font-size:0.88rem;color:#922B21;margin:0.8rem 0;}
.verdict-moderate{background:#FEF9E7;border:1px solid #F9E79F;border-radius:10px;padding:1rem 1.2rem;font-size:0.88rem;color:#7D6608;margin:0.8rem 0;}
.verdict-mild{background:#EBF5FB;border:1px solid #AED6F1;border-radius:10px;padding:1rem 1.2rem;font-size:0.88rem;color:#1A5276;margin:0.8rem 0;}

.metric-row{display:flex;gap:1.2rem;flex-wrap:wrap;margin:0.8rem 0;}
.metric-box{background:white;border:1px solid #E4E4E0;border-radius:10px;padding:0.7rem 1rem;min-width:120px;text-align:center;}
.metric-val{font-family:'Instrument Serif',serif!important;font-size:1.4rem;color:#1C1C1A;line-height:1;}
.metric-lbl{font-size:0.67rem;color:#888;text-transform:uppercase;letter-spacing:0.04em;margin-top:3px;}
.metric-box.red .metric-val{color:#C0392B;}
.metric-box.blue .metric-val{color:#2A5C8B;}
.metric-box.warn .metric-val{color:#E07B39;}

.explainer{background:white;border:1px solid #E4E4E0;border-radius:10px;padding:1rem 1.2rem;font-size:0.8rem;color:#555;line-height:1.7;margin:0.5rem 0 1rem;}
.section-title{font-size:0.95rem;font-weight:600;color:#1C1C1A;margin:1.2rem 0 0.4rem;}
.insight-box{background:#F0F5FB;border:1px solid #B3D0EE;border-radius:8px;padding:0.75rem 1rem;font-size:0.8rem;color:#1A3A5C;line-height:1.6;margin:0.5rem 0;}

section[data-testid="stSidebar"]{background:#F0F0EC!important;border-right:1px solid #E4E4E0!important;}
div[data-testid="stButton"]>button{background:#1C1C1A!important;color:white!important;border:none!important;border-radius:8px!important;font-size:0.82rem!important;font-weight:500!important;padding:0.5rem 1.2rem!important;}
div[data-testid="stButton"]>button:hover{background:#2A5C8B!important;}
div[data-testid="stSelectbox"]>div>div{border-radius:8px!important;font-size:0.84rem!important;}
div[data-testid="stAlert"]{border-radius:10px!important;}
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
for k,v in [("results",None),("df",None),("scenario",None),
             ("failure_labels",None),("cause",1),
             ("data_source","demo"),("uploaded_df",None),
             ("time_col",None),("event_col",None),("event_map",{})]:
    if k not in st.session_state: st.session_state[k] = v

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<span class="wordmark">⚙️ FailureMode</span>', unsafe_allow_html=True)
    st.markdown('<span class="tagline">Competing risks · reliability engineering</span>', unsafe_allow_html=True)

    st.markdown("**Data source**")
    data_source = st.radio("Source", ["Built-in demo", "Upload CSV"],
                           label_visibility="collapsed",
                           horizontal=True)
    st.session_state.data_source = data_source

    if data_source == "Built-in demo":
        scenario_key = st.selectbox(
            "Scenario", list(SCENARIOS.keys()),
            format_func=lambda k: SCENARIOS[k]["name"],
            label_visibility="collapsed"
        )
        sc = SCENARIOS[scenario_key]
        st.markdown(f"""
        <div style="background:white;border:1px solid #E4E4E0;border-radius:9px;
             padding:0.8rem 1rem;font-size:0.76rem;color:#555;line-height:1.6;margin:0.4rem 0;">
        <b style="color:#1C1C1A;">{sc['name']}</b><br>
        {sc['description']}<br><br>
        <b>Failure modes:</b><br>
        {"<br>".join(f"· {v}" for v in sc['failure_types'].values())}
        </div>""", unsafe_allow_html=True)

        st.markdown("**Failure mode to analyse**")
        cause = st.selectbox(
            "Failure cause", list(sc["failure_types"].keys()),
            format_func=lambda k: sc["failure_types"][k],
            label_visibility="collapsed"
        )
        st.session_state._scenario_key = scenario_key
        st.session_state._sc = sc
        st.session_state._cause = cause

    else:
        st.markdown("**Upload CSV**")
        uploaded = st.file_uploader("CSV file", type=["csv"],
                                     label_visibility="collapsed")
        if uploaded:
            try:
                udf = pd.read_csv(uploaded)
                st.session_state.uploaded_df = udf
                st.success(f"Loaded: {udf.shape[0]} rows, {udf.shape[1]} columns")

                numeric_cols = udf.select_dtypes(include="number").columns.tolist()
                all_cols     = udf.columns.tolist()

                st.markdown("**Time column**")
                time_col = st.selectbox("Time", numeric_cols,
                                         label_visibility="collapsed")

                st.markdown("**Event column**")
                event_col = st.selectbox("Event", all_cols,
                                          index=min(1, len(all_cols)-1),
                                          label_visibility="collapsed")

                if event_col:
                    unique_vals = sorted(udf[event_col].dropna().unique())
                    st.markdown(f"**Event codes found:** {unique_vals}")
                    st.markdown("*Code 0 = censored (still running). Label each failure code:*")

                    event_map = {}
                    non_zero  = [v for v in unique_vals if v != 0]
                    for val in non_zero:
                        label = st.text_input(f"Code {val} =",
                                               value=f"Failure type {int(val)}",
                                               key=f"label_{val}")
                        event_map[int(val)] = label

                    st.session_state.time_col  = time_col
                    st.session_state.event_col = event_col
                    st.session_state.event_map = event_map

                    cause_options = list(event_map.keys())
                    if cause_options:
                        st.markdown("**Failure mode to analyse**")
                        cause = st.selectbox(
                            "Cause", cause_options,
                            format_func=lambda k: event_map.get(k, str(k)),
                            label_visibility="collapsed"
                        )
                        st.session_state._cause = cause
            except Exception as e:
                st.error(f"Could not read file: {e}")

        st.markdown("""
        <div style="background:#FFF8E1;border:1px solid #FFE082;border-radius:8px;
             padding:0.6rem 0.9rem;font-size:0.74rem;color:#5D4037;margin-top:0.5rem;">
        <b>CSV format:</b> needs a time column (numeric) and an event column
        (0 = censored, 1/2/3 = failure types). Any additional columns are used as covariates.
        </div>""", unsafe_allow_html=True)
        scenario_key = None
        sc = None
        cause = st.session_state.get("_cause", 1)

    st.markdown("---")
    run_btn = st.button("▶ Run Analysis", use_container_width=True)

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.72rem;color:#aaa;line-height:1.7;">
    <b style="color:#666;">Methods:</b><br>
    · Kaplan-Meier (naïve, biased)<br>
    · Aalen-Johansen CIF (correct)<br>
    · Fine-Gray subdistribution model<br>
    · Cox PH + Schoenfeld residuals<br>
    · Bias quantification & E-value
    </div>""", unsafe_allow_html=True)

# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown('<span class="wordmark">FailureMode</span>', unsafe_allow_html=True)
st.markdown('<span class="tagline">Competing risks survival analysis for industrial machinery</span>', unsafe_allow_html=True)

if run_btn:
    with st.spinner("Running competing risks analysis..."):
        try:
            if st.session_state.data_source == "Built-in demo":
                sc_key = st.session_state.get("_scenario_key", list(SCENARIOS.keys())[0])
                df             = generate_dataset(sc_key)
                failure_labels = SCENARIOS[sc_key]["failure_types"]
                cause_sel      = st.session_state.get("_cause", 1)
                sc_meta        = SCENARIOS[sc_key]
            else:
                udf = st.session_state.uploaded_df
                if udf is None:
                    st.error("Please upload a CSV file first.")
                    st.stop()
                time_col  = st.session_state.time_col
                event_col = st.session_state.event_col
                event_map = st.session_state.event_map
                if not time_col or not event_col or not event_map:
                    st.error("Please configure all columns before running.")
                    st.stop()

                # Build standardised dataframe
                df = udf.copy()
                df["time"]  = pd.to_numeric(df[time_col], errors="coerce")
                df["event"] = pd.to_numeric(df[event_col], errors="coerce").fillna(0).astype(int)
                df = df.dropna(subset=["time"])

                # Covariates = numeric columns that aren't time/event
                skip = {time_col, event_col, "time", "event"}
                covariates = [c for c in df.select_dtypes(include="number").columns
                              if c not in skip]

                failure_labels = event_map
                cause_sel      = st.session_state.get("_cause", list(event_map.keys())[0])
                sc_meta        = {
                    "name": "Uploaded Dataset",
                    "unit": "time units",
                    "max_time": int(df["time"].max()),
                    "company_context": "your organization",
                }

            results = run_full_analysis(df, cause_sel, failure_labels)
            st.session_state.update({
                "df":             df,
                "results":        results,
                "scenario":       st.session_state.data_source,
                "failure_labels": failure_labels,
                "cause":          cause_sel,
                "_sc_meta":       sc_meta,
            })
            st.success("Analysis complete.")
        except Exception as e:
            st.error(f"Analysis error: {e}")
            import traceback; st.code(traceback.format_exc())

if st.session_state.results is None:
    st.info("Select a scenario and failure mode in the sidebar, then click **Run Analysis**.")
    st.markdown("""
    <div class="explainer">
    <b>The problem this tool solves:</b><br><br>
    In standard survival analysis, when a machine fails from <i>cause B</i> before it can fail from <i>cause A</i>,
    most tools treat it as "censored" — as if the machine just disappeared from the study.
    This is wrong. The machine didn't disappear. It failed from a competing cause.<br><br>
    Treating it as censored <b>inflates the estimated failure probability</b> of cause A,
    because you're pretending those machines were still at risk when they weren't.<br><br>
    The correct approach — <b>cumulative incidence functions via the Aalen-Johansen estimator</b> —
    accounts for all failure modes simultaneously. This tool shows both estimates side by side
    and quantifies exactly how large the bias is.
    </div>""", unsafe_allow_html=True)
    st.stop()

# ── Results ───────────────────────────────────────────────────────────────────
R    = st.session_state.results
df   = st.session_state.df
fl   = st.session_state.failure_labels
sc   = st.session_state.get("_sc_meta") or SCENARIOS.get(st.session_state.scenario, list(SCENARIOS.values())[0])
unit = sc.get("unit", "time units")

km   = R["km"]
cif  = R["cif"]
bias = R["bias"]
fg   = R["fine_gray"]
cox  = R["cox"]

# ── VERDICT ───────────────────────────────────────────────────────────────────
sev = bias["severity"]
cls = {"Severe":"verdict-severe","Moderate":"verdict-moderate","Mild":"verdict-mild"}[sev]
icon = {"Severe":"🔴","Moderate":"🟡","Mild":"🟢"}[sev]

st.markdown(f"""
<div class="{cls}">
{icon} <b>{sev} competing risks bias detected for {R['cause_label']}.</b><br>
{bias['interpretation']}
</div>""", unsafe_allow_html=True)

# ── KEY METRICS ───────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="metric-row">
  <div class="metric-box red">
    <div class="metric-val">{km['final_risk']:.1%}</div>
    <div class="metric-lbl">KM estimate (biased)</div>
  </div>
  <div class="metric-box blue">
    <div class="metric-val">{cif['final_risk']:.1%}</div>
    <div class="metric-lbl">CIF estimate (correct)</div>
  </div>
  <div class="metric-box warn">
    <div class="metric-val">+{bias['abs_bias']:.1%}</div>
    <div class="metric-lbl">Absolute overestimation</div>
  </div>
  <div class="metric-box warn">
    <div class="metric-val">{bias['rel_bias']:.1f}%</div>
    <div class="metric-lbl">Relative bias</div>
  </div>
  <div class="metric-box">
    <div class="metric-val">{R['n_events']}</div>
    <div class="metric-lbl">Events observed</div>
  </div>
  <div class="metric-box">
    <div class="metric-val">{R['n_total']}</div>
    <div class="metric-lbl">Total units</div>
  </div>
</div>""", unsafe_allow_html=True)

# ── TABS ──────────────────────────────────────────────────────────────────────
t1,t2,t3,t4,t5 = st.tabs([
    "📈 KM vs CIF",
    "📉 Bias Curve",
    "🔀 All Causes",
    "📊 Covariate Effects",
    "📋 Interpretation"
])

with t1:
    st.markdown('<div class="explainer"><b>Left:</b> Naïve Kaplan-Meier (dashed red) treats competing failures as censored — overestimates risk. <b>Right:</b> Correct Cumulative Incidence Function (solid blue) accounts for all failure modes. The gap between them is the bias.</div>', unsafe_allow_html=True)
    st.plotly_chart(plot_km_vs_cif(km, cif, R["cause_label"], unit),
                    use_container_width=True)

    c1,c2 = st.columns(2)
    with c1:
        st.markdown(f"""
        <div class="insight-box">
        <b>Naïve KM says:</b> {km['final_risk']:.1%} of machines will fail from {R['cause_label']}
        by {sc['max_time']} {unit}.
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="insight-box">
        <b>Correct CIF says:</b> {cif['final_risk']:.1%} — the KM estimate is
        {bias['rel_bias']:.1f}% too high because it ignores competing failure modes.
        </div>""", unsafe_allow_html=True)

with t2:
    st.markdown('<div class="explainer">This curve shows the absolute bias at every timepoint — how much the naïve KM overestimates failure probability compared to the correct CIF. The shaded area represents the cumulative error in failure probability predictions.</div>', unsafe_allow_html=True)
    st.plotly_chart(plot_bias_curve(bias, unit), use_container_width=True)

    st.markdown(f"""
    <div class="insight-box">
    <b>Peak bias:</b> +{bias['max_bias_val']:.1%} at {bias['max_bias_time']} {unit} into operation.
    In practical terms — if a maintenance team orders replacement parts based on the naïve estimate,
    they overstock {R['cause_label'].lower()} components by approximately {bias['rel_bias']:.0f}%.
    </div>""", unsafe_allow_html=True)

with t3:
    st.markdown('<div class="explainer">All failure modes plotted simultaneously. At any timepoint, the sum of all CIF curves equals the overall failure probability. This is impossible with standard KM — each KM curve ignores the others, so they can sum to more than 100%.</div>', unsafe_allow_html=True)
    st.plotly_chart(plot_all_causes(df, fl, unit), use_container_width=True)

    c1,c2 = st.columns([1,1])
    with c1:
        st.dataframe(R["summary_tbl"], hide_index=True, use_container_width=True)
    with c2:
        st.plotly_chart(plot_event_breakdown(df, fl), use_container_width=True)

with t4:
    st.markdown('<div class="explainer">Fine-Gray subdistribution hazard model — estimates the effect of each covariate on the cumulative incidence of this specific failure mode, correctly accounting for competing causes. SHR > 1 increases risk, SHR < 1 decreases it.</div>', unsafe_allow_html=True)
    st.plotly_chart(plot_covariate_effects(fg, R["cause_label"]),
                    use_container_width=True)

    if fg.get("success") and "summary" in fg:
        st.dataframe(fg["summary"].style.format({
            "coef":".3f","SHR":".3f","p_value":".4f",
            "ci_lower":".3f","ci_upper":".3f"
        }), use_container_width=True)
        if fg["significant"]:
            st.markdown(f"""
            <div class="insight-box">
            <b>Significant predictors of {R['cause_label']}:</b>
            {", ".join(fg['significant'])}.<br>
            {fg.get('note','')}
            </div>""", unsafe_allow_html=True)

with t5:
    st.markdown('<div class="section-title">Why Standard Survival Analysis Gets This Wrong</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="explainer">
    The Kaplan-Meier estimator was designed for a world where only one event type exists.
    When a machine fails from cause B, KM treats it as <i>censored</i> — as if it left the study intact.
    But it didn't leave intact. It failed. It can never fail from cause A now.<br><br>
    By treating competing failures as censored, KM <b>keeps those machines in the denominator</b>
    of the risk calculation even after they've failed. This artificially inflates the estimated
    probability of cause A, because you're dividing by a denominator that's too large.<br><br>
    The <b>Aalen-Johansen estimator</b> fixes this by computing the cumulative incidence function (CIF) —
    the probability of failing from cause k <i>before any other cause</i>. It correctly removes
    machines from the risk set when they fail from <i>any</i> cause, not just the one you're studying.
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-title">What This Means For Maintenance Planning</div>', unsafe_allow_html=True)
    km_final  = km["final_risk"]
    cif_final = cif["final_risk"]
    st.markdown(f"""
    <div class="explainer">
    If {sc['company_context']} has <b>1,000 units</b> and uses the naïve KM estimate:<br><br>
    · They predict <b>{km_final*1000:.0f} failures</b> from {R['cause_label']} over {sc['max_time']} {unit}<br>
    · The correct prediction is <b>{cif_final*1000:.0f} failures</b><br>
    · That's <b>{(km_final-cif_final)*1000:.0f} over-ordered replacement units</b><br><br>
    At even $500 per component, this is a <b>${(km_final-cif_final)*1000*500:,.0f} inventory overrun</b>
    from a single methodological error that most reliability engineers don't know they're making.
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-title">Statistical Notes</div>', unsafe_allow_html=True)
    conc = cox.get("concordance", "N/A") if cox.get("success") else "N/A"
    st.markdown(f"""
    <div class="explainer">
    <b>Cox PH concordance index:</b> {conc} (0.5 = random, 1.0 = perfect)<br>
    <b>Fine-Gray model:</b> {"Converged successfully" if fg.get("success") else "Did not converge"}<br>
    <b>Events analysed:</b> {R['n_events']} {R['cause_label']} failures out of {R['n_total']} units<br>
    <b>Censoring rate:</b> {(df['event']==0).sum()/len(df):.1%} (still running at end of study)
    </div>""", unsafe_allow_html=True)

st.markdown("""
<div style="text-align:center;font-size:0.68rem;color:#ccc;padding:2rem 0 0.5rem;">
FailureMode · Built with lifelines, scipy, statsmodels · Competing risks survival analysis
</div>""", unsafe_allow_html=True)