import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Global Health AI",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=Space+Mono:wght@400;700&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
    background-color: #EAECF2;
    color: #1E2333;
}

.stApp { background-color: #EAECF2; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background-color: #D6D9E4 !important;
    border-right: 1px solid #C4C8D8 !important;
}
section[data-testid="stSidebar"] * { color: #1E2333 !important; }
section[data-testid="stSidebar"] .stMarkdown { color: #5A6080 !important; }

div[data-baseweb="select"] > div {
    background-color: #EAECF2 !important;
    border-color: #B0B6CC !important;
    border-radius: 8px !important;
    color: #1E2333 !important;
}
div[data-baseweb="select"] * { color: #1E2333 !important; }

/* ── Hero Header ── */
.hero-bar {
    display: flex;
    align-items: center;
    gap: 16px;
    padding: 28px 0 10px 0;
    border-bottom: 1px solid #C4C8D8;
    margin-bottom: 28px;
}
.hero-badge {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #3D56CC;
    border: 1px solid #B0BFEE;
    padding: 4px 10px;
    border-radius: 4px;
    background: #DDE3F8;
}
.hero-title {
    font-size: 2.1rem;
    font-weight: 700;
    color: #1E2333;
    letter-spacing: -0.03em;
    line-height: 1;
}
.hero-title span { color: #3D56CC; }
.hero-sub {
    font-size: 0.85rem;
    color: #7A82A0;
    font-weight: 400;
    margin-top: 4px;
    letter-spacing: 0.02em;
}

/* ── Region Strip ── */
.region-strip {
    background: #D6D9E4;
    border: 1px solid #C4C8D8;
    border-radius: 12px;
    padding: 18px 24px;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    gap: 12px;
}
.region-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #7A82A0;
}
.region-name {
    font-size: 1.4rem;
    font-weight: 700;
    color: #1E2333;
}
.region-year {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: #3D56CC;
    border: 1px solid #B0BFEE;
    padding: 3px 8px;
    border-radius: 4px;
    background: #DDE3F8;
    margin-left: auto;
}

/* ── Metric Cards ── */
div[data-testid="metric-container"] {
    background: #D6D9E4 !important;
    border: 1px solid #C4C8D8 !important;
    border-radius: 12px !important;
    padding: 18px 20px !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06) !important;
    transition: border-color 0.2s, transform 0.2s !important;
}
div[data-testid="metric-container"]:hover {
    border-color: #B0BFEE !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 16px rgba(61,86,204,0.1) !important;
}
div[data-testid="metric-container"] label,
div[data-testid="metric-container"] label * {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.62rem !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    color: #3A3F58 !important;
    -webkit-text-fill-color: #3A3F58 !important;
}
div[data-testid="metric-container"] [data-testid="stMetricValue"],
div[data-testid="metric-container"] [data-testid="stMetricValue"] *,
div[data-testid="metric-container"] [data-testid="stMetricValue"] div,
div[data-testid="metric-container"] [data-testid="stMetricValue"] p,
div[data-testid="metric-container"] [data-testid="stMetricValue"] span {
    font-family: 'Space Mono', monospace !important;
    font-size: 1.6rem !important;
    font-weight: 700 !important;
    color: #1E2333 !important;
    -webkit-text-fill-color: #1E2333 !important;
}
[data-testid="stMetric"] * {
    color: #1E2333 !important;
    -webkit-text-fill-color: #1E2333 !important;
}

/* ── Section Labels ── */
.section-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.62rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #7A82A0;
    margin-bottom: 14px;
    padding-bottom: 10px;
    border-bottom: 1px solid #C4C8D8;
}

/* ── Risk Panel ── */
.risk-panel {
    background: #D6D9E4;
    border: 1px solid #C4C8D8;
    border-radius: 12px;
    padding: 24px;
    height: 100%;
}
.risk-low    { border-left: 4px solid #1BA87A !important; background: #CBE8DF !important; }
.risk-medium { border-left: 4px solid #C98A1A !important; background: #E8DECA !important; }
.risk-high   { border-left: 4px solid #C83030 !important; background: #E8CACA !important; }

.risk-level-tag {
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    padding: 5px 12px;
    border-radius: 4px;
    margin-bottom: 14px;
}
.tag-low  { background: #B5DECE; color: #12704F; border: 1px solid #8ECBB5; }
.tag-med  { background: #DED0B5; color: #7A4F0A; border: 1px solid #CBB88E; }
.tag-high { background: #DEB5B5; color: #7A0A0A; border: 1px solid #CB8E8E; }

.risk-value {
    font-family: 'Space Mono', monospace;
    font-size: 2.6rem;
    font-weight: 700;
    line-height: 1;
    margin-bottom: 8px;
}
.risk-desc {
    font-size: 0.88rem;
    color: #4A5070;
    line-height: 1.6;
}

/* ── Divider ── */
hr {
    border-color: #C4C8D8 !important;
    margin: 28px 0 !important;
}

/* ── Expander ── */
details {
    background: #D6D9E4 !important;
    border: 1px solid #C4C8D8 !important;
    border-radius: 12px !important;
}
details summary { color: #5A6080 !important; font-size: 0.85rem !important; }

/* ── Sidebar branding ── */
.sidebar-brand {
    font-family: 'Space Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #3D56CC !important;
    margin-bottom: 4px;
}
.sidebar-logo {
    font-size: 1.5rem;
    font-weight: 700;
    color: #1E2333 !important;
    margin-bottom: 24px;
}
.sidebar-meta {
    font-size: 0.78rem;
    color: #7A82A0 !important;
    line-height: 1.7;
}
.sidebar-meta span { color: #3D56CC !important; }
</style>
""", unsafe_allow_html=True)

# ── Data & Model ──
model = joblib.load("new_model.pkl")
df = pd.read_csv("final.csv")

# ── Sidebar ──
with st.sidebar:
    st.markdown('<p class="sidebar-brand">Global Health AI</p>', unsafe_allow_html=True)
    st.markdown('<p class="sidebar-logo">🌍 EpiScan</p>', unsafe_allow_html=True)

    st.markdown("**Target Region**")
    countries = sorted(df["Country"].unique())
    selected_country = st.selectbox("", countries, label_visibility="collapsed")

    st.divider()
    st.markdown("""
    <p class="sidebar-meta">
    <span>Features</span><br>TB · Water · Sanitation<br>Poverty · Nutrition
    </p>
    """, unsafe_allow_html=True)

# ── Hero Header ──
st.markdown("""
<div class="hero-bar">
    <div>
        <div class="hero-badge">Epidemiological Intelligence</div>
        <div class="hero-title">Global Disease <span>Risk</span> AI</div>
        <div class="hero-sub">Predictive outbreak forecasting powered by Random Forest · WHO & World Bank datasets</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Data ──
country_data = df[df["Country"] == selected_country]
latest_data = country_data.sort_values(by="Year", ascending=False).iloc[0]

input_data = pd.DataFrame([{
    'TB_Incidence':            latest_data["TB_Incidence"],
    'Water_Access_Pct':        latest_data["Water_Access_Pct"],
    'Sanitation_Access_Pct':   latest_data["Sanitation_Access_Pct"],
    'Poverty_Rate':            latest_data["Poverty_Rate"],
    'Severe Wasting':          latest_data["Severe Wasting"],
    'Stunting':                latest_data["Stunting"],
    'Underweight':             latest_data["Underweight"]
}])

prediction = model.predict(input_data)[0]

# ── Region Strip ──
st.markdown(f"""
<div class="region-strip">
    <div>
        <div class="region-label">Selected Region</div>
        <div class="region-name">{selected_country}</div>
    </div>
    <div class="region-year">Data Year · {int(latest_data['Year'])}</div>
</div>
""", unsafe_allow_html=True)

# ── Metrics ──
st.markdown('<div class="section-label">📡 &nbsp; Region Health Indicators</div>', unsafe_allow_html=True)
col1, col2, col3, col4 = st.columns(4)
col1.metric("TB Incidence /100k", f"{latest_data['TB_Incidence']:.1f}")
col2.metric("Water Access", f"{latest_data['Water_Access_Pct']:.1f}%")
col3.metric("Sanitation Access", f"{latest_data['Sanitation_Access_Pct']:.1f}%")
col4.metric("Poverty Rate", f"{latest_data['Poverty_Rate']:.1f}%")

col5, col6, col7, _ = st.columns(4)
col5.metric("Severe Wasting", f"{latest_data['Severe Wasting']:.1f}%")
col6.metric("Stunting Rate", f"{latest_data['Stunting']:.1f}%")
col7.metric("Underweight Rate", f"{latest_data['Underweight']:.1f}%")

st.divider()

# ── Risk Assessment ──
st.markdown('<div class="section-label">🤖 &nbsp; AI Malaria Risk Assessment</div>', unsafe_allow_html=True)

col_gauge, col_risk = st.columns([1.1, 1])

with col_gauge:
    if prediction < 10000:
        bar_color = "#1BA87A"
        gauge_bg  = "#CBE8DF"
        step_colors = [
            {'range': [0, 10000],                              'color': "#B5DECE"},
            {'range': [10000, 100000],                         'color': "#DED0B5"},
            {'range': [100000, max(500000, prediction * 1.5)], 'color': "#DEB5B5"}
        ]
    elif prediction < 100000:
        bar_color = "#C98A1A"
        gauge_bg  = "#E8DECA"
        step_colors = [
            {'range': [0, 10000],                              'color': "#B5DECE"},
            {'range': [10000, 100000],                         'color': "#DED0B5"},
            {'range': [100000, max(500000, prediction * 1.5)], 'color': "#DEB5B5"}
        ]
    else:
        bar_color = "#C83030"
        gauge_bg  = "#E8CACA"
        step_colors = [
            {'range': [0, 10000],                              'color': "#B5DECE"},
            {'range': [10000, 100000],                         'color': "#DED0B5"},
            {'range': [100000, max(500000, prediction * 1.5)], 'color': "#DEB5B5"}
        ]

    max_range = max(500000, prediction * 1.5)
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prediction,
        title={'text': "Predicted Malaria Cases", 'font': {'size': 14, 'color': '#7A82A0', 'family': 'Space Mono'}},
        number={'font': {'size': 38, 'color': '#1E2333', 'family': 'Space Mono'}, 'valueformat': ','},
        gauge={
            'axis': {
                'range': [None, max_range],
                'tickwidth': 1,
                'tickcolor': "#C4C8D8",
                'tickfont': {'color': '#7A82A0', 'family': 'Space Mono', 'size': 10}
            },
            'bar': {'color': bar_color, 'thickness': 0.22},
            'bgcolor': gauge_bg,
            'borderwidth': 1,
            'bordercolor': "#C4C8D8",
            'steps': step_colors,
            'threshold': {
                'line': {'color': bar_color, 'width': 3},
                'thickness': 0.8,
                'value': prediction
            }
        }
    ))
    fig_gauge.update_layout(
        height=320,
        margin=dict(l=30, r=30, t=60, b=10),
        paper_bgcolor='rgba(0,0,0,0)',
        font={'color': '#1E2333'}
    )
    st.plotly_chart(fig_gauge, use_container_width=True)

with col_risk:
    if prediction < 10000:
        panel_class = "risk-low"
        tag_class   = "tag-low"
        tag_text    = "● LOW RISK"
        value_color = "#12704F"
        description = (
            "Predicted case load sits below the critical threshold. "
            "The current combination of water access, sanitation coverage, "
            "and nutritional health creates a strong barrier against outbreak escalation."
        )
    elif prediction < 100000:
        panel_class = "risk-medium"
        tag_class   = "tag-med"
        tag_text    = "◆ MODERATE RISK"
        value_color = "#7A4F0A"
        description = (
            "Rising vulnerability detected. Moderate gaps in sanitation, water access, "
            "or nutritional stability are creating conditions where malaria transmission "
            "could escalate without targeted intervention."
        )
    else:
        panel_class = "risk-high"
        tag_class   = "tag-high"
        tag_text    = "▲ HIGH RISK"
        value_color = "#7A0A0A"
        description = (
            "Critical vulnerability threshold exceeded. High poverty, poor sanitation, "
            "and widespread malnutrition have severely weakened population defenses. "
            "Immediate coordinated public health intervention is indicated."
        )

    st.markdown(f"""
    <div class="risk-panel {panel_class}">
        <div class="risk-level-tag {tag_class}">{tag_text}</div>
        <div class="risk-value" style="color:{value_color}">{int(prediction):,}</div>
        <div style="font-family:'Space Mono',monospace;font-size:0.65rem;letter-spacing:0.12em;
                    text-transform:uppercase;color:#7A82A0;margin-bottom:14px;">
            Projected Cases
        </div>
        <div class="risk-desc">{description}</div>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ── Charts ──
st.markdown('<div class="section-label">📊 &nbsp; Socioeconomic & Infrastructure Analysis</div>', unsafe_allow_html=True)
col_bar, col_donut = st.columns(2)

CHART_BG = "#D6D9E4"

with col_bar:
    chart_df = pd.DataFrame({
        "Metric": ["Severe Wasting", "Stunting", "Underweight", "Poverty Rate"],
        "Value":  [
            latest_data["Severe Wasting"],
            latest_data["Stunting"],
            latest_data["Underweight"],
            latest_data["Poverty_Rate"]
        ]
    })
    fig_bar = px.bar(
        chart_df, x="Metric", y="Value", text="Value",
        color="Metric",
        color_discrete_sequence=["#3D56CC", "#1BA87A", "#C98A1A", "#C83030"]
    )
    fig_bar.update_traces(
        texttemplate='%{text:.1f}%',
        textposition='outside',
        textfont=dict(family='Space Mono', size=11, color='#4A5070'),
        marker_line_width=0
    )
    fig_bar.update_layout(
        showlegend=False,
        height=360,
        plot_bgcolor=CHART_BG,
        paper_bgcolor=CHART_BG,
        title=dict(text="Nutritional & Economic Indicators", font=dict(family='Space Grotesk', size=14, color='#5A6080')),
        xaxis=dict(tickfont=dict(family='Space Mono', size=10, color='#7A82A0'), gridcolor='#C4C8D8', linecolor='#C4C8D8'),
        yaxis=dict(tickfont=dict(family='Space Mono', size=10, color='#7A82A0'), gridcolor='#C4C8D8', linecolor='#C4C8D8', ticksuffix='%'),
        margin=dict(l=0, r=0, t=40, b=0)
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with col_donut:
    infra_df = pd.DataFrame({
        "Category": ["Water Access", "Water Gap", "Sanitation Access", "Sanitation Gap"],
        "Value": [
            latest_data["Water_Access_Pct"],
            100 - latest_data["Water_Access_Pct"],
            latest_data["Sanitation_Access_Pct"],
            100 - latest_data["Sanitation_Access_Pct"]
        ],
        "Type": ["Water", "Water", "Sanitation", "Sanitation"]
    })
    fig_donut = px.sunburst(
        infra_df, path=['Type', 'Category'], values='Value', color='Category',
        color_discrete_map={
            "Water Access":      "#3D56CC",
            "Water Gap":         "#B0B6CC",
            "Sanitation Access": "#1BA87A",
            "Sanitation Gap":    "#A0BAAF"
        }
    )
    fig_donut.update_layout(
        height=360,
        paper_bgcolor=CHART_BG,
        title=dict(text="Infrastructure Coverage Breakdown", font=dict(family='Space Grotesk', size=14, color='#5A6080')),
        margin=dict(t=40, l=0, r=0, b=0)
    )
    fig_donut.update_traces(textfont=dict(family='Space Mono', size=11))
    st.plotly_chart(fig_donut, use_container_width=True)

# ── Raw Data ──
with st.expander("📂  View Raw Historical Dataset"):
    st.dataframe(
        country_data.sort_values(by="Year", ascending=False),
        use_container_width=True
    )