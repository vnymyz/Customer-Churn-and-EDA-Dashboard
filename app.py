import streamlit as st
import pandas as pd
import pickle
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Customer Churn App",
    page_icon="📊",
    layout="wide"
)

# ── Load model artifacts ──────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

@st.cache_data
def load_data():
    df = pd.read_csv("customer-churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    df = df.drop_duplicates()
    return df

model, scaler = load_model()
df = load_data()

# ── Sidebar navigation ────────────────────────────────────────────────────────
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio("Go to", ["🤖 Churn Predictor", "📈 EDA Dashboard"])

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — CHURN PREDICTOR
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🤖 Churn Predictor":

    st.title("🤖 Customer Churn Predictor")
    st.write("Fill in the key customer details to predict churn risk.")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("📅 Subscription")
        tenure = st.slider("Tenure (months)", 0, 72, 12,
                           help="How long the customer has been subscribed")
        contract = st.selectbox("Contract Type",
                                ["Month-to-month", "One year", "Two year"])
        monthly_charges = st.slider("Monthly Charges ($)", 0, 150, 70)
        total_charges = tenure * monthly_charges

    with col2:
        st.subheader("🌐 Internet & Support")
        internet_service = st.selectbox("Internet Service",
                                        ["DSL", "Fiber optic", "No"])
        if internet_service != "No":
            tech_support = st.selectbox("Tech Support?", ["No", "Yes"])
            online_security = st.selectbox("Online Security?", ["No", "Yes"])
        else:
            tech_support = "No"
            online_security = "No"

    with col3:
        st.subheader("💳 Payment & Profile")
        payment = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        senior = st.selectbox("Senior Citizen?", ["No", "Yes"])
        partner = st.selectbox("Has Partner?", ["Yes", "No"])

    st.markdown("---")
    predict_button = st.button("🔍 Predict Churn Risk", use_container_width=True)

    # ── Build full feature vector ─────────────────────────────────────────────
    no_internet = internet_service == "No"

    def inet(val):
        return "No internet service" if no_internet else val

    row = {
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "gender_Male": False,
        "Partner_Yes": partner == "Yes",
        "Dependents_Yes": False,
        "PhoneService_Yes": True,
        "MultipleLines_No phone service": False,
        "MultipleLines_Yes": False,
        "InternetService_Fiber optic": internet_service == "Fiber optic",
        "InternetService_No": no_internet,
        "OnlineSecurity_No internet service": inet(online_security) == "No internet service",
        "OnlineSecurity_Yes": inet(online_security) == "Yes",
        "OnlineBackup_No internet service": no_internet,
        "OnlineBackup_Yes": False,
        "DeviceProtection_No internet service": no_internet,
        "DeviceProtection_Yes": False,
        "TechSupport_No internet service": inet(tech_support) == "No internet service",
        "TechSupport_Yes": inet(tech_support) == "Yes",
        "StreamingTV_No internet service": no_internet,
        "StreamingTV_Yes": False,
        "StreamingMovies_No internet service": no_internet,
        "StreamingMovies_Yes": False,
        "Contract_One year": contract == "One year",
        "Contract_Two year": contract == "Two year",
        "PaperlessBilling_Yes": True,
        "PaymentMethod_Credit card (automatic)": payment == "Credit card (automatic)",
        "PaymentMethod_Electronic check": payment == "Electronic check",
        "PaymentMethod_Mailed check": payment == "Mailed check",
    }

    input_df = pd.DataFrame([row])
    num_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    input_df[num_cols] = scaler.transform(input_df[num_cols])

    for col in model.feature_names_in_:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[model.feature_names_in_]

    # ── Result ────────────────────────────────────────────────────────────────
    if predict_button:
        probability = model.predict_proba(input_df)[0][1]

        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            if probability < 0.4:
                st.success(f"### 🟢 LOW Risk\n**{probability:.0%}** churn probability")
            elif probability < 0.6:
                st.warning(f"### 🟡 MEDIUM Risk\n**{probability:.0%}** churn probability")
            else:
                st.error(f"### 🔴 HIGH Risk\n**{probability:.0%}** churn probability")

            st.markdown("**Risk Factors:**")
            factors = []
            if tenure < 12:
                factors.append("🔴 New customer")
            if contract == "Month-to-month":
                factors.append("🔴 Month-to-month contract")
            if monthly_charges > 80:
                factors.append("🔴 High monthly charges")
            if internet_service == "Fiber optic":
                factors.append("🟠 Fiber optic user")
            if tech_support == "No" and not no_internet:
                factors.append("🔴 No tech support")
            if online_security == "No" and not no_internet:
                factors.append("🔴 No online security")
            if payment == "Electronic check":
                factors.append("🟠 Electronic check payment")
            if contract == "Two year":
                factors.append("🟢 Two-year contract")
            if not factors:
                factors.append("🟢 No major risk factors")
            for f in factors:
                st.write(f)

        with res_col2:
            fig = go.Figure(go.Bar(
                x=["No Churn", "Churn"],
                y=[1 - probability, probability],
                marker_color=["#2ecc71", "#e74c3c"],
                text=[f"{(1-probability):.0%}", f"{probability:.0%}"],
                textposition="outside"
            ))
            fig.update_layout(
                title="Churn Probability",
                yaxis=dict(range=[0, 1.1], tickformat=".0%"),
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — EDA DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 EDA Dashboard":

    st.title("📈 Customer Churn — EDA Dashboard")

    COLORS = {"Yes": "#e74c3c", "No": "#2ecc71"}

    # ── Sidebar filters (only shown on this page) ─────────────────────────────
    st.sidebar.markdown("---")
    st.sidebar.subheader("🔎 Filters")

    contract_opts = df["Contract"].unique().tolist()
    sel_contract = st.sidebar.multiselect(
        "Contract Type", contract_opts, default=contract_opts
    )

    internet_opts = df["InternetService"].unique().tolist()
    sel_internet = st.sidebar.multiselect(
        "Internet Service", internet_opts, default=internet_opts
    )

    sel_senior = st.sidebar.multiselect(
        "Senior Citizen", [0, 1], default=[0, 1],
        format_func=lambda x: "Senior" if x == 1 else "Non-Senior"
    )

    tenure_min, tenure_max = int(df["tenure"].min()), int(df["tenure"].max())
    sel_tenure = st.sidebar.slider(
        "Tenure Range (months)", tenure_min, tenure_max, (tenure_min, tenure_max)
    )

    charge_min, charge_max = float(df["MonthlyCharges"].min()), float(df["MonthlyCharges"].max())
    sel_charge = st.sidebar.slider(
        "Monthly Charges ($)", charge_min, charge_max, (charge_min, charge_max)
    )

    # Apply filters
    fdf = df[
        df["Contract"].isin(sel_contract) &
        df["InternetService"].isin(sel_internet) &
        df["SeniorCitizen"].isin(sel_senior) &
        df["tenure"].between(*sel_tenure) &
        df["MonthlyCharges"].between(*sel_charge)
    ]

    if fdf.empty:
        st.warning("No data matches the selected filters.")
        st.stop()

    overall_churn_rate = (df["Churn"] == "Yes").mean()

    # ── KPI row (updates with filters) ───────────────────────────────────────
    total_f   = len(fdf)
    churned_f = (fdf["Churn"] == "Yes").sum()
    rate_f    = churned_f / total_f
    avg_monthly_f = fdf["MonthlyCharges"].mean()
    avg_tenure_f  = fdf["tenure"].mean()

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Customers (filtered)", f"{total_f:,}", f"{total_f - len(df):,}")
    k2.metric("Churned", f"{churned_f:,}")
    k3.metric("Churn Rate", f"{rate_f:.1%}",
              delta=f"{rate_f - overall_churn_rate:+.1%} vs overall",
              delta_color="inverse")
    k4.metric("Avg Monthly Charge", f"${avg_monthly_f:.0f}")
    k5.metric("Avg Tenure", f"{avg_tenure_f:.0f} mo")

    st.caption(f"Showing **{total_f:,}** of {len(df):,} customers based on filters.")
    st.markdown("---")

    # ── Row 1: Churn distribution + Contract ─────────────────────────────────
    r1c1, r1c2 = st.columns(2)

    with r1c1:
        counts = fdf["Churn"].value_counts().reset_index()
        counts.columns = ["Churn", "Count"]
        fig = px.pie(counts, names="Churn", values="Count",
                     color="Churn", color_discrete_map=COLORS,
                     title="Churn Distribution",
                     hole=0.4)
        fig.update_traces(textinfo="percent+label")
        st.plotly_chart(fig, use_container_width=True)

    with r1c2:
        # Churn rate % per contract (not raw count) — more useful
        ct = fdf.groupby("Contract")["Churn"].value_counts(normalize=True).mul(100)
        ct = ct.rename("Pct").reset_index()
        fig = px.bar(ct, x="Contract", y="Pct", color="Churn",
                     barmode="group", color_discrete_map=COLORS,
                     title="Churn Rate % by Contract Type",
                     labels={"Pct": "Percentage (%)"},
                     text_auto=".1f")
        st.plotly_chart(fig, use_container_width=True)

    # ── Row 2: Tenure + Monthly Charges box ──────────────────────────────────
    r2c1, r2c2 = st.columns(2)

    with r2c1:
        fig = px.box(fdf, x="Churn", y="tenure", color="Churn",
                     color_discrete_map=COLORS,
                     title="Tenure vs Churn",
                     labels={"tenure": "Tenure (months)"},
                     points="outliers")
        st.plotly_chart(fig, use_container_width=True)

    with r2c2:
        fig = px.box(fdf, x="Churn", y="MonthlyCharges", color="Churn",
                     color_discrete_map=COLORS,
                     title="Monthly Charges vs Churn",
                     labels={"MonthlyCharges": "Monthly Charges ($)"},
                     points="outliers")
        st.plotly_chart(fig, use_container_width=True)

    # ── Row 3: Internet Service + Payment Method ──────────────────────────────
    r3c1, r3c2 = st.columns(2)

    with r3c1:
        inet = fdf.groupby("InternetService")["Churn"].value_counts(normalize=True).mul(100)
        inet = inet.rename("Pct").reset_index()
        fig = px.bar(inet, x="InternetService", y="Pct", color="Churn",
                     barmode="group", color_discrete_map=COLORS,
                     title="Churn Rate % by Internet Service",
                     labels={"Pct": "Percentage (%)"},
                     text_auto=".1f")
        st.plotly_chart(fig, use_container_width=True)

    with r3c2:
        pm = fdf.groupby("PaymentMethod")["Churn"].value_counts(normalize=True).mul(100)
        pm = pm.rename("Pct").reset_index()
        fig = px.bar(pm, x="PaymentMethod", y="Pct", color="Churn",
                     barmode="group", color_discrete_map=COLORS,
                     title="Churn Rate % by Payment Method",
                     labels={"Pct": "Percentage (%)"},
                     text_auto=".1f")
        fig.update_xaxes(tickangle=15)
        st.plotly_chart(fig, use_container_width=True)

    # ── Row 4: Tenure histogram + Scatter ────────────────────────────────────
    r4c1, r4c2 = st.columns(2)

    with r4c1:
        fig = px.histogram(fdf, x="tenure", color="Churn", nbins=36,
                           color_discrete_map=COLORS,
                           title="Tenure Distribution by Churn",
                           labels={"tenure": "Tenure (months)"},
                           barmode="overlay", opacity=0.7)
        st.plotly_chart(fig, use_container_width=True)

    with r4c2:
        sample = fdf.sample(min(1000, len(fdf)), random_state=42)
        fig = px.scatter(sample, x="tenure", y="MonthlyCharges", color="Churn",
                         color_discrete_map=COLORS,
                         title=f"Tenure vs Monthly Charges (n={len(sample):,})",
                         opacity=0.6,
                         hover_data=["Contract", "InternetService", "PaymentMethod"])
        st.plotly_chart(fig, use_container_width=True)

    # ── Feature Explorer ──────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🔬 Feature Explorer")
    st.caption("Pick any feature to see its churn rate breakdown.")

    cat_cols = [
        "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
        "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
        "Contract", "PaperlessBilling", "PaymentMethod"
    ]

    fe_col1, fe_col2 = st.columns([1, 3])
    with fe_col1:
        selected_feature = st.selectbox("Feature", cat_cols)
        chart_type = st.radio("Chart", ["Churn Rate %", "Raw Count"])

    with fe_col2:
        if chart_type == "Churn Rate %":
            grp = fdf.groupby(selected_feature)["Churn"].value_counts(normalize=True).mul(100)
            grp = grp.rename("Pct").reset_index()
            fig = px.bar(grp, x=selected_feature, y="Pct", color="Churn",
                         barmode="group", color_discrete_map=COLORS,
                         title=f"Churn Rate % by {selected_feature}",
                         labels={"Pct": "Percentage (%)"},
                         text_auto=".1f")
        else:
            grp = fdf.groupby([selected_feature, "Churn"]).size().reset_index(name="Count")
            fig = px.bar(grp, x=selected_feature, y="Count", color="Churn",
                         barmode="group", color_discrete_map=COLORS,
                         title=f"Customer Count by {selected_feature}",
                         text_auto=True)
        fig.update_xaxes(tickangle=15)
        st.plotly_chart(fig, use_container_width=True)

    # ── Cohort Comparison ─────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("⚖️ Cohort Comparison")
    st.caption("Compare churn rate between two custom segments.")

    cc1, cc2 = st.columns(2)

    with cc1:
        st.markdown("**Segment A**")
        seg_a_contract = st.selectbox("Contract A", ["All"] + contract_opts, key="seg_a_c")
        seg_a_internet = st.selectbox("Internet A", ["All"] + internet_opts, key="seg_a_i")

    with cc2:
        st.markdown("**Segment B**")
        seg_b_contract = st.selectbox("Contract B", ["All"] + contract_opts, key="seg_b_c")
        seg_b_internet = st.selectbox("Internet B", ["All"] + internet_opts, key="seg_b_i")

    def apply_seg(base, contract_f, internet_f):
        d = base.copy()
        if contract_f != "All":
            d = d[d["Contract"] == contract_f]
        if internet_f != "All":
            d = d[d["InternetService"] == internet_f]
        return d

    seg_a = apply_seg(fdf, seg_a_contract, seg_a_internet)
    seg_b = apply_seg(fdf, seg_b_contract, seg_b_internet)

    def seg_stats(d, label):
        if d.empty:
            return {"Segment": label, "Customers": 0, "Churn Rate": 0, "Avg Tenure": 0, "Avg Monthly ($)": 0}
        return {
            "Segment": label,
            "Customers": len(d),
            "Churn Rate": f"{(d['Churn']=='Yes').mean():.1%}",
            "Avg Tenure": f"{d['tenure'].mean():.0f} mo",
            "Avg Monthly ($)": f"${d['MonthlyCharges'].mean():.0f}",
        }

    comp_df = pd.DataFrame([seg_stats(seg_a, "Segment A"), seg_stats(seg_b, "Segment B")])
    st.dataframe(comp_df.set_index("Segment"), use_container_width=True)

    if not seg_a.empty and not seg_b.empty:
        rate_a = (seg_a["Churn"] == "Yes").mean()
        rate_b = (seg_b["Churn"] == "Yes").mean()
        fig = go.Figure(go.Bar(
            x=["Segment A", "Segment B"],
            y=[rate_a, rate_b],
            marker_color=["#3498db", "#9b59b6"],
            text=[f"{rate_a:.1%}", f"{rate_b:.1%}"],
            textposition="outside"
        ))
        fig.update_layout(
            title="Churn Rate: Segment A vs B",
            yaxis=dict(range=[0, 1], tickformat=".0%"),
            height=300
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Static insight metrics ────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("💡 Dataset-wide Insights")

    mtm_churn    = df[df["Contract"] == "Month-to-month"]["Churn"].value_counts(normalize=True).get("Yes", 0)
    fiber_churn  = df[df["InternetService"] == "Fiber optic"]["Churn"].value_counts(normalize=True).get("Yes", 0)
    echeck_churn = df[df["PaymentMethod"] == "Electronic check"]["Churn"].value_counts(normalize=True).get("Yes", 0)
    new_churn    = df[df["tenure"] <= 12]["Churn"].value_counts(normalize=True).get("Yes", 0)

    i1, i2, i3, i4 = st.columns(4)
    i1.metric("Month-to-month churn rate", f"{mtm_churn:.0%}",
              f"{mtm_churn - overall_churn_rate:+.0%} vs avg")
    i2.metric("Fiber optic churn rate", f"{fiber_churn:.0%}",
              f"{fiber_churn - overall_churn_rate:+.0%} vs avg")
    i3.metric("Electronic check churn rate", f"{echeck_churn:.0%}",
              f"{echeck_churn - overall_churn_rate:+.0%} vs avg")
    i4.metric("New customers churn rate (≤12mo)", f"{new_churn:.0%}",
              f"{new_churn - overall_churn_rate:+.0%} vs avg")
