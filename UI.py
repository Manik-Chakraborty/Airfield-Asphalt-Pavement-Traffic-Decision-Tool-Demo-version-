# -*- coding: utf-8 -*-

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(page_title="Airfield Traffic Decision Toolkit", layout="wide")


POS_LABEL = "Safe"  # your positive label: "Safe" vs "Overload"

RISK_GUIDANCE = pd.DataFrame([
    {"Risk Level": "Low", "Interpretation": "≤ ~5% overloaded misclassified", "P(Safe) threshold": 0.75},
    {"Risk Level": "Medium", "Interpretation": "≤ ~10% overloaded misclassified", "P(Safe) threshold": 0.68},
    {"Risk Level": "High", "Interpretation": "≤ ~15% overloaded misclassified", "P(Safe) threshold": 0.63},
    {"Risk Level": "Very High", "Interpretation": "≤ ~20% overloaded misclassified", "P(Safe) threshold": 0.52},
])

# ---- must match training feature names exactly ----
SAT_COL  = "Degree of saturation"
WT_COL   = "Gross Wt. (lbs)"
THK_COL  = "Total Structure_Thickness (in)"
SOIL_COL = "Subgrade Soil Types"
FEATURE_COLS = [SAT_COL, WT_COL, THK_COL, SOIL_COL]

# -----------------------------
# LOAD RESOURCES
# -----------------------------
@st.cache_resource
def load_model():
    return joblib.load("airfield_rf_model.joblib")

@st.cache_data
def load_dropdowns():
    aircraft_df = pd.read_csv("aircraft_weights.csv")
    soil_df = pd.read_csv("soil_types.csv")

    aircraft_list = sorted(aircraft_df["Aircraft"].dropna().unique().tolist())
    soil_list = sorted(soil_df["SoilType"].dropna().unique().tolist())

    # dict lookup: Aircraft -> GrossWt_lbs
    weight_lookup = dict(zip(aircraft_df["Aircraft"], aircraft_df["GrossWt_lbs"]))
    return aircraft_list, soil_list, weight_lookup

model = load_model()
aircraft_list, soil_list, weight_lookup = load_dropdowns()

# -----------------------------
# SCORING LOGIC (threshold)
# -----------------------------
def score_with_threshold(model, X_input: pd.DataFrame, p_safe_threshold: float, pos_label: str = "Safe") -> pd.DataFrame:
    # Assumes sklearn Pipeline with a step named "rf"
    classes = model.named_steps["rf"].classes_
    if pos_label not in classes:
        raise ValueError(f"'{pos_label}' not in model classes: {classes}")

    safe_idx = list(classes).index(pos_label)

    proba = model.predict_proba(X_input)
    p_safe = proba[:, safe_idx]
    p_over = 1.0 - p_safe  # binary assumption

    op_condition = np.where(p_safe >= p_safe_threshold, "Safe", "Overload")

    out = X_input.copy()
    out["Prob(Safe)"] = p_safe
    out["Prob(Overload)"] = p_over
    out["Operational Condition"] = op_condition
    return out

# -----------------------------
# UI
# -----------------------------
st.markdown(
    "<h1 style='text-align: center; font-size: 48px; margin-bottom: 30px;'>"
    "Airfield Asphalt Pavement Traffic Decision Toolkit — Demo Version"
    "</h1>",
    unsafe_allow_html=True
)
col_l, col_c, col_r = st.columns([1, 2, 1])
with col_l:
    st.image("logo.png", width=180)
with col_c:
    st.image("Aircraft.jpg", width=700)
with col_r:
    st.image("FAA logo.png", width=170)


st.subheader("Scenario inputs")

c1, c2, c3, c4 = st.columns(4)
with c1:
    soil = st.selectbox("Subgrade Soil Type", soil_list, key="soil_sel")
with c2:
    sat = st.number_input("Degree of saturation (Decimal)", value=0.75, key="sat_in")
with c3:
    thk = st.number_input("Total Structure Thickness (in)", value=12.0, key="thk_in")
with c4:
    p_thr = st.number_input("P(Safe) threshold", min_value=0.0, max_value=1.0, value=0.50, step=0.01, key="pthr_in")

st.subheader("Aircraft traffic mix")

selected = st.multiselect("Select aircraft", aircraft_list, key="ac_multisel")

# ---- Multiple user-defined aircraft ----
ud_on = st.checkbox("Add user-defined aircraft (not in list)", key="ud_on")
user_defined = []
if ud_on:
    ud_n = st.number_input("How many user-defined aircraft?", min_value=1, max_value=50, value=1, step=1, key="ud_n")

    st.markdown("### User-defined aircraft")
    for i in range(int(ud_n)):
        d1, d2 = st.columns([2, 1])
        with d1:
            name = st.text_input(f"Aircraft name #{i+1}", value=f"User aircraft {i+1}", key=f"ud_name_{i}")
        with d2:
            wt = st.number_input(f"Gross Wt. (lbs) #{i+1}", value=300000.0, step=1000.0, key=f"ud_wt_{i}")

        # store (keep even if name blank; we'll validate later)
        user_defined.append((name, wt))

run = st.button("Evaluate", key="run_btn")

if run:
    rows = []

    # From dropdown aircraft
    for ac in selected:
        if ac not in weight_lookup:
            st.error(f"Missing weight for aircraft '{ac}' in aircraft_weights.csv.")
            st.stop()

        rows.append({
            "Aircraft": ac,
            WT_COL: float(weight_lookup[ac]),
            SAT_COL: float(sat),
            THK_COL: float(thk),
            SOIL_COL: soil
        })

    # From user-defined aircraft
    if ud_on:
        for (name, wt) in user_defined:
            name_clean = (name or "").strip()
            if name_clean == "":
                continue  # skip blank names
            if wt is None:
                continue

            rows.append({
                "Aircraft": name_clean,
                WT_COL: float(wt),
                SAT_COL: float(sat),
                THK_COL: float(thk),
                SOIL_COL: soil
            })

    if len(rows) == 0:
        st.warning("Select at least one aircraft and/or add at least one user-defined aircraft with a name.")
    else:
        scenario = pd.DataFrame(rows)

        # Ensure feature order matches training
        X_input = scenario[FEATURE_COLS].copy()

        try:
            scored = score_with_threshold(model, X_input, p_thr, pos_label=POS_LABEL)
        except Exception as e:
            st.error(f"Scoring failed: {e}")
            st.stop()

        # Add display columns
        scored.insert(0, "Aircraft", scenario["Aircraft"].values)

        # Sort by probability of safe
        scored = scored.sort_values("Prob(Safe)", ascending=False).reset_index(drop=True)

        st.subheader("Results")


        def highlight_condition(row):
            if row["Operational Condition"] == "Safe":
                return ["background-color: #28a745; color: white; font-weight: 600"] * len(row)
            else:
                return ["background-color: #dc3545; color: white; font-weight: 600"] * len(row)


        styled = scored.style.apply(highlight_condition, axis=1).format({
            "Prob(Safe)": "{:.4f}",
            "Prob(Overload)": "{:.4f}",
            "Gross Wt. (lbs)": "{:,.0f}",
        })

        st.subheader("Results")
        st.dataframe(styled, use_container_width=True)

        csv = scored.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download results (CSV)",
            data=csv,
            file_name="traffic_mix_results.csv",
            mime="text/csv",
            key="dl_btn"
        )

st.markdown("---")
st.caption("Risk-level guidance (reference only). The user has to choose the risk level by setting the P(Safe) threshold above:")
st.dataframe(RISK_GUIDANCE, use_container_width=True)
st.markdown("---")


st.markdown(
    """
    <div style="text-align:center; color:gray; font-size:13px;">
        Developed by 
        <b><br> Manik Chakraborty (PhD student), Dr. Eshan V Dave, Dr. Jo E Sias, Dr. Majid Ghayoomi </b><br>
         Civil & Environmental Engineering, University of New Hampshire,  Durham, NH 03824, USA <br>
         <b> Dr. Navneet Garg <br>
         Federal Aviation Administration, Washington, DC 20591, USA
    </div>
    """,
    unsafe_allow_html=True
)
