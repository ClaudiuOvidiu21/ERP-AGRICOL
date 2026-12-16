"""
ERP AGRICOL — Platformă de inteligență de piață, corelații și scenarii
după modelul Policriză, dedicată agribusiness-ului din România.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from data_feeds import (
    fetch_bnr_rates,
    fetch_brm_port_constanta,
    fetch_dual_news,
    fetch_exchange_history,
)
from polycrisis_engine import (
    CROP_PARAMS,
    PILLAR_ORDER,
    POLYCRISIS_PRESETS,
    build_polycrisis_network_figure,
    compute_correlations,
    compute_polycrisis_scores,
    simulate_polycrisis_scenario,
)

st.set_page_config(
    page_title="ERP AGRICOL | Port Constanța, Burse & Scenarii",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Stil executiv "Polycrisis Command Center" (dark-slate + emerald + amber/crimson alerts)
st.markdown(
    """
    <style>
    .stApp { background-color: #0B1120 !important; color: #F1F5F9 !important; }
    header[data-testid="stHeader"] { background-color: #0B1120 !important; }
    section[data-testid="stSidebar"] {
        background-color: #0F172A !important;
        border-right: 1px solid #1E293B;
    }
    .block-container { padding-top: 2.2rem !important; padding-bottom: 2.2rem !important; }
    h1, h2, h3, h4 { color: #F8FAFC !important; }

    /* Contrast ridicat pentru toate etichetele, textele radio, slidere și explicații */
    div[data-testid="stWidgetLabel"] label,
    div[data-testid="stWidgetLabel"] p,
    div[data-testid="stRadio"] label p,
    div[data-testid="stCaptionContainer"] p,
    div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stMarkdownContainer"] li {
        color: #E2E8F0 !important;
    }

    /* Menține textul închis la culoare în interiorul câmpurilor albe de input/select */
    input, textarea { color: #0F172A !important; }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div { color: #0F172A !important; }
    ul[role="listbox"] li { color: #0F172A !important; }

    /* Tab-uri clare și vizibile */
    button[data-baseweb="tab"] p {
        color: #CBD5E1 !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] p {
        color: #34D399 !important;
    }

    /* Carduri KPI și etichete metrici */
    div[data-testid="stMetric"] {
        background-color: #111C30 !important;
        border: 1px solid #24344D !important;
        border-radius: 12px;
        padding: 0.85rem 1rem;
    }
    div[data-testid="stMetricLabel"] p,
    div[data-testid="stMetricLabel"] label {
        color: #CBD5E1 !important;
        font-size: 0.84rem !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetricValue"] div {
        color: #F8FAFC !important;
        font-size: 1.38rem !important;
        font-weight: 700 !important;
    }

    /* Casete info / alertă și butoane integrate în tema închisă */
    div[data-testid="stAlert"] {
        background-color: #132238 !important;
        border: 1px solid #254166 !important;
        color: #E2E8F0 !important;
        border-radius: 10px;
    }
    div[data-testid="stAlert"] p { color: #E2E8F0 !important; }
    div.stButton > button {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        border: 1px solid #334155 !important;
        border-radius: 8px;
        font-weight: 600 !important;
    }
    div.stButton > button p { color: #F8FAFC !important; }
    div.stButton > button:hover {
        background-color: #15803D !important;
        border-color: #22C55E !important;
    }

    /* Chat messages */
    div[data-testid="stChatMessage"] {
        background-color: #111C30 !important;
        border: 1px solid #1E293B !important;
        border-radius: 10px;
    }

    .hero-box {
        background: linear-gradient(135deg, #0F172A 0%, #143628 55%, #1E293B 100%);
        border: 1px solid #1E3A2F;
        border-radius: 14px;
        padding: 1.35rem 1.7rem;
        margin-bottom: 1.1rem;
        box-shadow: 0 8px 24px rgba(0,0,0,0.35);
    }
    .hero-title { font-size: 1.65rem; font-weight: 800; color: #F8FAFC !important; margin: 0; letter-spacing: -0.02em; }
    .hero-sub { font-size: 0.93rem; color: #A7F3D0 !important; margin: 0.35rem 0 0 0; }
    .news-card {
        background: #111C30;
        border: 1px solid #1E293B;
        border-left: 4px solid #38BDF8;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.7rem;
    }
    .news-card.bullish { border-left-color: #EF4444; }
    .news-card.bearish { border-left-color: #22C55E; }
    .news-card.neutral { border-left-color: #64748B; }
    .pill {
        display: inline-block; padding: 0.16rem 0.55rem; border-radius: 999px;
        font-size: 0.73rem; font-weight: 600; margin-right: 0.35rem;
    }
    .pill-ro { background: #1E3A8A; color: #BFDBFE; }
    .pill-intl { background: #3B0764; color: #E9D5FF; }
    .pill-cat { background: #064E3B; color: #A7F3D0; }
    .pill-bull { background: #7F1D1D; color: #FECACA; }
    .pill-bear { background: #14532D; color: #BBF7D0; }
    .pill-neut { background: #1E293B; color: #CBD5E1; }

    /* Ascunde elementele implicite Streamlit în limba engleză */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    .stDeployButton { display: none; }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_gemini_key(sidebar_val: str) -> str:
    if sidebar_val.strip():
        return sidebar_val.strip()
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()


def run_polycrisis_ai(
    api_key: str,
    question: str,
    bnr: Dict[str, Any],
    brm: Dict[str, Any],
    mkt_sum: Dict[str, Any],
    poly_scores: Dict[str, Any],
    top_corrs: List[Dict[str, Any]],
    crop: str,
    sim: Dict[str, Any],
    news: List[Dict[str, Any]],
) -> str:
    """Analist AI sistemic alimentat cu Port Constanța (BRM), burse, corelații reale și știri."""
    brm_lines = "\n".join(
        [
            f"- {r['Zona']}: Grâu={r['Grâu panificație']} RON/t, Porumb={r['Porumb']} RON/t, Floarea-soarelui={r['Floarea-soarelui']} RON/t, Rapiță={r['Rapiță']} RON/t"
            for r in brm["prices"]
        ]
    )
    corr_lines = "\n".join([f"- {c['Pereche']}: r = {c['Corelație (r)']:+.2f} ({c['Intensitate']})" for c in top_corrs[:5]])
    news_lines = "\n".join(
        [f"- [{n['scope']} | {n['pillar']} | {n['signal']}] {n['title']} ({n['source']})" for n in news[:10]]
    )

    context = f"""
INDICE AGRO-POLICRIZĂ LIVE: {poly_scores['composite']}/100 ({poly_scores['regime']})
SCORURI PE PILONI: {poly_scores['pillar_scores']}

DATE MACRO & BURSE INTERNAȚIONALE:
- BNR EUR/RON: {bnr['eur_ron']} lei ({bnr['eur_delta_pct']:+.2f}%) | USD/RON: {bnr['usd_ron']} lei
- Grâu Bursă: {mkt_sum['wheat_eur']} EUR/t ({mkt_sum['wheat_chg']:+.2f}%) | Porumb Bursă: {mkt_sum['corn_eur']} EUR/t ({mkt_sum['corn_chg']:+.2f}%)
- Petrol Brent: {mkt_sum['brent_usd']} USD/bbl ({mkt_sum['brent_chg']:+.2f}%) | Gaze Naturale: {mkt_sum['natgas_usd']} USD ({mkt_sum['natgas_chg']:+.2f}%)

COTAȚII BRM & PORT CONSTANȚA ({brm['week_label']}):
{brm_lines}

TOP CORELAȚII STATISTICE (PEARSON r):
{corr_lines}

SCENARIU ACTIV FERMĂ ({crop}):
- Prag rentabilitate stocare g*: {sim['breakeven_pct']:+.2f}% (preț indiferență: {sim['breakeven_price_ron_t']} RON/t)
- Preț simulat local: {sim['sim_local_price_ron_t']} RON/t | FOB Constanța simulat: {sim['sim_fob_price_ron_t']} RON/t
- Rezultat net stocare: {sim['storage_net_ron']:+,.0f} RON | Șoc cost inputuri energie: {sim['energy_extra_cost_total']:+,.0f} RON
- Impact net compus Policriză: {sim['polycrisis_combined_net']:+,.0f} RON ({sim['polycrisis_combined_ha']:+.1f} RON/ha)

ȘTIRI NAȚIONALE & INTERNAȚIONALE RECENTE:
{news_lines}
""".strip()

    if not api_key:
        top_pillar = max(poly_scores["pillar_scores"].items(), key=lambda x: x[1])
        c0 = top_corrs[0] if top_corrs else {"Pereche": "Grâu ↔ FOB Constanța", "Corelație (r)": 0.85}
        return (
            f"### Sinteză sistemică Agro-Policriză *(mod fără cheie API — adaugă cheia gratuită Gemini API în meniul din stânga pentru chat AI avansat)*\n\n"
            f"1. **Indice compozit de risc:** **{poly_scores['composite']}/100** (*{poly_scores['regime']}*). Principalul focar de presiune actual este pilonul **{top_pillar[0]}** ({top_pillar[1]}/100).\n"
            f"2. **Cea mai puternică corelație măsurată:** **{c0['Pereche']}** ($r = {c0['Corelație (r)']:+.2f}$), confirmând transmisia directă a șocurilor externe și valutare în prețurile interne.\n"
            f"3. **Decizie operațională pentru {crop}:** Pragul tău de rentabilitate la stocare este **{sim['breakeven_price_ron_t']} RON/t** (**{sim['breakeven_pct']:+.1f}%**). În scenariul activ, efectul compus (valorificare + șoc inputuri) este de **{sim['polycrisis_combined_net']:+,.0f} RON** (**{sim['polycrisis_combined_ha']:+.1f} RON/ha**)."
        )

    sys_prompt = (
        "Ești un analist strategic de risc sistemic și marketing agricol specializat în analiza de tip Policriză "
        "pentru agribusiness-ul din România și bazinul Mării Negre. Explici clar cum interacționează șocurile "
        "(geopolitică, petrol/gaze, curs EUR/RON, Port Constanța FOB, burse internaționale) și oferi recomandări "
        "concrete de valorificare și acoperire a riscului pentru fermier. Răspunde în limba română, structurat și bazat strict pe datele primite."
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    payload = {
        "systemInstruction": {"parts": [{"text": sys_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": f"{context}\n\nÎNTREBAREA UTILIZATORULUI:\n{question}"}]}],
        "generationConfig": {"temperature": 0.35, "maxOutputTokens": 950},
    }
    try:
        r = requests.post(url, json=payload, timeout=22)
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    except Exception as exc:
        return f"Eroare la conectarea cu Gemini API: {exc}. Verifică cheia introdusă în meniul din stânga."


# --- ÎNCĂRCARE DATE LIVE ---
bnr_data = fetch_bnr_rates()
brm_data = fetch_brm_port_constanta()
hist_df, mkt_summary = fetch_exchange_history(bnr_data["eur_ron"], bnr_data["usd_ron"])
news_items = fetch_dual_news(max_per_source=5)
poly_scores = compute_polycrisis_scores(news_items, mkt_summary, bnr_data)
corr_matrix, top_corrs = compute_correlations(hist_df)

# Extragere valori BRM pentru zona selectată și FOB Constanța
brm_df = pd.DataFrame(brm_data["prices"])
brm_by_zone = {r["Zona"]: r for r in brm_data["prices"]}
fob_wheat_live = float(brm_by_zone.get("FOB CONSTANȚA", {}).get("Grâu panificație", 1352.0))
if np.isnan(fob_wheat_live):
    fob_wheat_live = 1352.0
fob_corn_live = float(brm_by_zone.get("FOB CONSTANȚA", {}).get("Porumb", 1323.0))
if np.isnan(fob_corn_live):
    fob_corn_live = 1323.0

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### 🌾 ERP AGRICOL")
    api_key_input = st.text_input(
        "Cheie Google Gemini API (gratuită)",
        type="password",
        placeholder="AIzaSy...",
        help="Gratuită din Google AI Studio (aistudio.google.com).",
    )
    active_key = get_gemini_key(api_key_input)
    if active_key:
        st.success("Analist AI conectat (Gemini)")
    else:
        st.info("Mod sinteză automată activ (fără cheie API).")

    st.divider()
    st.markdown("### 🚜 Profilul Fermei")
    selected_crop = st.selectbox("Cultura analizată", list(CROP_PARAMS.keys()))
    selected_zone = st.selectbox("Zona de livrare BRM", ["EST", "VEST", "SUD"])
    area_ha = st.number_input("Suprafață cultivată (ha)", min_value=20.0, max_value=20000.0, value=690.0, step=50.0)
    yield_t_ha = st.number_input(
        "Randament estimat (t/ha)", min_value=0.5, max_value=18.0, value=float(CROP_PARAMS[selected_crop]["yield_t_ha"]), step=0.2
    )

    # Preț implicit preluat automat din tabelul BRM pentru zona aleasă
    col_map = {
        "Grâu de panificație": "Grâu panificație",
        "Porumb boabe": "Porumb",
        "Floarea-soarelui": "Floarea-soarelui",
        "Rapiță": "Rapiță",
    }
    zone_val = brm_by_zone.get(selected_zone, {}).get(col_map[selected_crop], np.nan)
    default_spot = float(zone_val) if (zone_val is not None and not np.isnan(zone_val)) else 1150.0
    local_spot = st.number_input("Preț spot local (RON/t)", min_value=300.0, max_value=6000.0, value=default_spot, step=10.0)

    fob_ref = fob_wheat_live if selected_crop == "Grâu de panificație" else (
        fob_corn_live if selected_crop == "Porumb boabe" else default_spot * 1.08
    )
    storage_type = st.radio("Infrastructură depozitare", ["Depozit propriu (cost marginal)", "Depozitare la terți (tarif complet)"])

    if st.button("🔄 Reîncarcă toate fluxurile live", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# --- HEADER ---
st.markdown(
    f"""
    <div class="hero-box">
        <p class="hero-title">🌾 ERP AGRICOL — Radar Sistemic pentru Agribusiness & Port Constanța</p>
        <p class="hero-sub">Model de interdependență a crizelor (A × B × C): Știri Naționale & Internaționale • Cotații BRM FOB Constanța • Burse & Energie • Corelații & Scenarii</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- KPI BAR ---
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric(
    "Indice Agro-Policriză",
    f"{poly_scores['composite']:.0f} / 100",
    delta=f"{poly_scores['regime']} ({poly_scores['elevated_count']}/6 piloni activi)",
    delta_color="inverse",
)
m2.metric(
    f"FOB Constanța Grâu",
    f"{fob_wheat_live:,.0f} RON/t",
    delta=f"{fob_wheat_live / bnr_data['eur_ron']:.1f} EUR/t (BRM)",
)
m3.metric(
    "Grâu Bursă Externă",
    f"{mkt_summary['wheat_eur']:.1f} EUR/t",
    delta=f"{mkt_summary['wheat_chg']:+.2f}% zilnic",
)
m4.metric(
    f"BNR EUR/RON ({bnr_data['date']})",
    f"{bnr_data['eur_ron']:.4f} lei",
    delta=f"{bnr_data['eur_delta_pct']:+.2f}%",
)
m5.metric(
    "Petrol Brent (Proxy Inputuri)",
    f"{mkt_summary['brent_usd']:.1f} USD",
    delta=f"{mkt_summary['brent_chg']:+.2f}% | Gaz: {mkt_summary['natgas_usd']:.2f}",
)

# --- TABS ---
t_net, t_port, t_sim, t_news, t_ai = st.tabs(
    [
        "🕸️ Rețeaua Policrizei",
        "⚓ Port Constanța (BRM), Burse & Corelații",
        "🎛️ Simulator Scenarii Compuse (A×B×C)",
        "📰 Știri Naționale & Internaționale",
        "🤖 Analist AI Policriză",
    ]
)

# === TAB 1: REȚEAUA POLICRIZEI ===
with t_net:
    col_n1, col_n2 = st.columns([1.65, 1.0])
    with col_n1:
        st.subheader("Harta de Contagiune Sistemică (6 Piloni → Port Constanța → Marja Fermei)")
        st.caption(
            "Inspirat din modelul Policriză: crizele nu se adună simplu (A + B), ci se amplifică reciproc (A × B). "
            "Trece mouse-ul peste noduri și conexiuni pentru a vedea mecanismul de transmisie."
        )
        net_fig = build_polycrisis_network_figure(poly_scores["pillar_scores"], poly_scores["composite"])
        st.plotly_chart(net_fig, use_container_width=True)

    with col_n2:
        st.subheader("Intensitatea Pilonilor în Timp Real")
        p_df = pd.DataFrame(
            {
                "Pilon": PILLAR_ORDER,
                "Stres": [poly_scores["pillar_scores"][p] for p in PILLAR_ORDER],
            }
        ).sort_values("Stres", ascending=True)
        bar_colors = ["#DC2626" if v >= 65 else ("#D97706" if v >= 50 else "#0284C7") for v in p_df["Stres"]]
        fig_p = go.Figure(
            go.Bar(
                x=p_df["Stres"],
                y=p_df["Pilon"],
                orientation="h",
                marker_color=bar_colors,
                text=[f"{v:.0f}/100" for v in p_df["Stres"]],
                textposition="outside",
            )
        )
        fig_p.update_traces(textfont=dict(color="#F8FAFC", size=12))
        fig_p.update_layout(
            paper_bgcolor="#0F172A",
            plot_bgcolor="#0F172A",
            font=dict(color="#F1F5F9", size=12),
            xaxis=dict(
                range=[0, 115],
                title=dict(text="Scor Stres (0–100)", font=dict(color="#CBD5E1")),
                tickfont=dict(color="#CBD5E1"),
                gridcolor="#1E293B",
            ),
            yaxis=dict(
                title="",
                tickfont=dict(color="#F8FAFC", size=12),
                automargin=True,
            ),
            height=360,
            margin=dict(l=10, r=30, t=15, b=35),
        )
        st.plotly_chart(fig_p, use_container_width=True)

        ro_cnt = sum(1 for n in news_items if n["scope"] == "Național")
        intl_cnt = sum(1 for n in news_items if n["scope"] == "Internațional")
        st.info(
            f"**Flux analizat:** {ro_cnt} știri naționale + {intl_cnt} știri internaționale, "
            f"corelate cu {mkt_summary['observations']} ședințe bursiere și cotațiile BRM ({brm_data['week_label']})."
        )

# === TAB 2: PORT CONSTANȚA, BURSE & CORELAȚII ===
with t_port:
    st.subheader(f"Cotații Oficiale BRM & Port Constanța — {brm_data['week_label']}")
    c_tbl, c_tr = st.columns([1.25, 1.0])

    with c_tbl:
        st.dataframe(brm_df, use_container_width=True, hide_index=True)
        basis_fob = round(local_spot - fob_ref, 1)
        st.caption(
            f"Diferențial zona **{selected_zone}** față de **FOB Constanța** pentru {selected_crop}: **{basis_fob:+.1f} RON/t** "
            "(reflectă costul logistic până la terminalul portuar și puterea locală de negociere)."
        )

    with c_tr:
        hist_fob_df = pd.DataFrame(brm_data["fob_history"])
        fig_fob = go.Figure()
        fig_fob.add_trace(go.Scatter(x=hist_fob_df["Săptămâna"], y=hist_fob_df["FOB Grâu (RON/t)"], mode="lines+markers", name="FOB Constanța Grâu", line=dict(color="#22C55E", width=3)))
        fig_fob.add_trace(go.Scatter(x=hist_fob_df["Săptămâna"], y=hist_fob_df["Est Grâu (RON/t)"], mode="lines+markers", name="Zona Est Grâu", line=dict(color="#38BDF8", width=2.5, dash="dash")))
        fig_fob.add_trace(go.Scatter(x=hist_fob_df["Săptămâna"], y=hist_fob_df["FOB Porumb (RON/t)"], mode="lines+markers", name="FOB Constanța Porumb", line=dict(color="#F59E0B", width=3)))
        fig_fob.update_layout(
            title=dict(text="Dinamica săptămânală BRM: FOB Constanța vs. Piața Internă", font=dict(color="#F8FAFC")),
            paper_bgcolor="#0F172A",
            plot_bgcolor="#0F172A",
            font=dict(color="#F1F5F9"),
            legend=dict(font=dict(color="#F1F5F9")),
            xaxis=dict(tickfont=dict(color="#CBD5E1"), gridcolor="#1E293B"),
            yaxis=dict(title=dict(text="RON/tonă", font=dict(color="#CBD5E1")), tickfont=dict(color="#CBD5E1"), gridcolor="#1E293B"),
            height=300,
            margin=dict(l=15, r=15, t=40, b=20),
        )
        st.plotly_chart(fig_fob, use_container_width=True)

    st.divider()
    st.subheader("Matricea de Corelații (Pearson r): Burse, Energie, Curs EUR/RON & Paritate FOB Constanța")
    col_hm, col_pairs = st.columns([1.35, 1.0])

    with col_hm:
        fig_hm = px.imshow(
            corr_matrix,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        fig_hm.update_layout(
            paper_bgcolor="#0F172A",
            plot_bgcolor="#0F172A",
            font=dict(color="#F1F5F9", size=11),
            xaxis=dict(tickfont=dict(color="#E2E8F0")),
            yaxis=dict(tickfont=dict(color="#E2E8F0")),
            coloraxis_colorbar=dict(tickfont=dict(color="#E2E8F0")),
            height=430,
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig_hm, use_container_width=True)

    with col_pairs:
        st.markdown("#### Cele mai puternice legături detectate")
        st.caption("Roșu (+1.0) = evoluează sincron; Albastru (−1.0) = relație inversă.")
        st.dataframe(pd.DataFrame(top_corrs[:8]), use_container_width=True, hide_index=True)

# === TAB 3: SIMULATOR SCENARII COMPUSE ===
with t_sim:
    st.subheader(f"Simulator Scenarii Policriză (A × B × C) — {selected_crop} ({area_ha:,.0f} ha)")
    preset_choice = st.selectbox("Alege un scenariu predefinit de criză sau personalizează manual", list(POLYCRISIS_PRESETS.keys()))
    preset_vals = POLYCRISIS_PRESETS[preset_choice]

    s_c1, s_c2, s_c3, s_c4, s_c5 = st.columns(5)
    with s_c1:
        ext_price_pct = st.slider("Șoc bursă externă (%)", -25.0, 30.0, float(preset_vals["ext_price_pct"]) if preset_vals else 10.0, 1.0)
    with s_c2:
        fob_basis_pct = st.slider("Șoc bază Port Constanța (%)", -12.0, 12.0, float(preset_vals["fob_basis_pct"]) if preset_vals else 0.0, 0.5)
    with s_c3:
        fx_pct = st.slider("Șoc curs EUR/RON (%)", -10.0, 15.0, float(preset_vals["fx_pct"]) if preset_vals else 2.0, 0.5)
    with s_c4:
        energy_input_pct = st.slider("Șoc energie & îngrășăminte (%)", -15.0, 35.0, float(preset_vals["energy_input_pct"]) if preset_vals else 8.0, 1.0)
    with s_c5:
        storage_months = st.slider("Durată stocare (luni)", 0, 9, int(preset_vals["storage_months"]) if preset_vals else 6, 1)

    sim_res = simulate_polycrisis_scenario(
        crop=selected_crop,
        area_ha=area_ha,
        yield_t_ha=yield_t_ha,
        local_spot_ron_t=local_spot,
        fob_constanta_ron_t=fob_ref,
        storage_months=storage_months,
        storage_type=storage_type,
        ext_price_pct=ext_price_pct,
        fob_basis_pct=fob_basis_pct,
        fx_pct=fx_pct,
        energy_input_pct=energy_input_pct,
    )

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Preț local simulat", f"{sim_res['sim_local_price_ron_t']:,.0f} RON/t", delta=f"FOB Constanța: {sim_res['sim_fob_price_ron_t']:,.0f} RON/t")
    r2.metric("Prag rentabilitate stocare (g*)", f"{sim_res['breakeven_price_ron_t']:,.0f} RON/t", delta=f"{sim_res['breakeven_pct']:+.2f}% necesar")
    r3.metric("Rezultat net arbitraj stocare", f"{sim_res['storage_net_ron']:+,.0f} RON", delta=f"{sim_res['storage_net_ron_t']:+.1f} RON/t")
    r4.metric(
        "Impact compus Policriză (Stocare − Inputuri)",
        f"{sim_res['polycrisis_combined_net']:+,.0f} RON",
        delta=f"{sim_res['polycrisis_combined_ha']:+.1f} RON/ha (Șoc energie: {-sim_res['energy_extra_cost_total']:+,.0f} RON)",
    )

    ch1, ch2 = st.columns(2)
    with ch1:
        fig_wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=["absolute", "relative", "relative", "relative", "total"],
                x=["Venit Recoltă", "Variație Piață & Curs", "Cost Complet Stocare", "Șoc Energie/Inputuri", "Rezultat Ajustat"],
                y=[
                    sim_res["vb0_ron"],
                    sim_res["vbt_ron"] - sim_res["vb0_ron"],
                    -sim_res["storage_burden_ron"],
                    -sim_res["energy_extra_cost_total"],
                    0,
                ],
                increasing={"marker": {"color": "#22C55E"}},
                decreasing={"marker": {"color": "#EF4444"}},
                totals={"marker": {"color": "#38BDF8"}},
            )
        )
        fig_wf.update_layout(
            title=dict(text="Descompunerea efectului compus Policriză la nivelul fermei (RON)", font=dict(color="#F8FAFC")),
            paper_bgcolor="#0F172A",
            plot_bgcolor="#0F172A",
            font=dict(color="#F1F5F9"),
            xaxis=dict(tickfont=dict(color="#E2E8F0")),
            yaxis=dict(tickfont=dict(color="#CBD5E1"), gridcolor="#1E293B"),
            height=390,
            margin=dict(l=15, r=15, t=45, b=20),
        )
        st.plotly_chart(fig_wf, use_container_width=True)

    with ch2:
        pts = list(range(-20, 26, 5))
        own_curve, third_curve = [], []
        for shock in pts:
            o = simulate_polycrisis_scenario(
                selected_crop, area_ha, yield_t_ha, local_spot, fob_ref, max(storage_months, 1),
                "Depozit propriu (cost marginal)", float(shock), fob_basis_pct, fx_pct, energy_input_pct
            )
            t = simulate_polycrisis_scenario(
                selected_crop, area_ha, yield_t_ha, local_spot, fob_ref, max(storage_months, 1),
                "Depozitare la terți (tarif complet)", float(shock), fob_basis_pct, fx_pct, energy_input_pct
            )
            own_curve.append(o["polycrisis_combined_net"])
            third_curve.append(t["polycrisis_combined_net"])

        fig_s = go.Figure()
        fig_s.add_trace(go.Scatter(x=pts, y=own_curve, mode="lines+markers", name="Depozit propriu", line=dict(color="#22C55E", width=3)))
        fig_s.add_trace(go.Scatter(x=pts, y=third_curve, mode="lines+markers", name="Depozitare la terți", line=dict(color="#F59E0B", width=3, dash="dash")))
        fig_s.add_hline(y=0, line_dash="dot", line_color="#94A3B8")
        fig_s.update_layout(
            title=dict(text="Rezultat net compus în funcție de șocul bursei externe (%)", font=dict(color="#F8FAFC")),
            xaxis=dict(title=dict(text="Șoc bursă externă (%)", font=dict(color="#CBD5E1")), tickfont=dict(color="#CBD5E1"), gridcolor="#1E293B"),
            yaxis=dict(title=dict(text="RON / fermă", font=dict(color="#CBD5E1")), tickfont=dict(color="#CBD5E1"), gridcolor="#1E293B"),
            legend=dict(font=dict(color="#F1F5F9")),
            paper_bgcolor="#0F172A",
            plot_bgcolor="#0F172A",
            font=dict(color="#F1F5F9"),
            height=390,
            margin=dict(l=15, r=15, t=45, b=20),
        )
        st.plotly_chart(fig_s, use_container_width=True)

# === TAB 4: ȘTIRI NAȚIONALE & INTERNAȚIONALE ===
with t_news:
    st.subheader("Radar Dual de Știri: România & Internațional")
    f1, f2 = st.columns([1, 2])
    with f1:
        scope_sel = st.multiselect("Arie geografică", ["Național", "Internațional"], default=["Național", "Internațional"])
    with f2:
        pillar_sel = st.multiselect("Pilon Policriză", PILLAR_ORDER, default=PILLAR_ORDER)

    filtered_news = [n for n in news_items if n["scope"] in scope_sel and n["pillar"] in pillar_sel]
    col_ro, col_intl = st.columns(2)

    def render_cards(container, items_subset):
        with container:
            if not items_subset:
                st.caption("Nicio știre pentru filtrele curente.")
            for item in items_subset:
                sc_cls = "pill-ro" if item["scope"] == "Național" else "pill-intl"
                sg_cls = "pill-bull" if item["tone"] == "bullish" else ("pill-bear" if item["tone"] == "bearish" else "pill-neut")
                link_html = f'<a href="{item["link"]}" target="_blank" style="color:#38BDF8;font-size:0.84rem;">Deschide sursa →</a>' if item["link"] else ""
                st.markdown(
                    f"""
                    <div class="news-card {item['tone']}">
                        <span class="pill {sc_cls}">{item['scope']}</span>
                        <span class="pill pill-cat">{item['pillar']}</span>
                        <span class="pill {sg_cls}">{item['signal']}</span>
                        <div style="color:#94A3B8;font-size:0.78rem;margin-top:0.35rem;">{item['source']} • {item['published']}</div>
                        <div style="color:#F8FAFC;font-weight:700;font-size:0.98rem;margin:0.3rem 0;">{item['title']}</div>
                        <div style="color:#CBD5E1;font-size:0.86rem;margin-bottom:0.35rem;">{item['summary']}</div>
                        {link_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    col_ro.markdown("#### 🇷🇴 Flux Național (Agribusiness & Economie)")
    render_cards(col_ro, [n for n in filtered_news if n["scope"] == "Național"][:8])

    col_intl.markdown("#### 🌍 Flux Internațional (UE, Geopolitică & Piețe)")
    intl_subset = [n for n in filtered_news if n["scope"] == "Internațional"][:8]
    if intl_subset and col_intl.button("🇷🇴 Traduce și sintetizează știrile internaționale în română", use_container_width=True):
        if active_key:
            with col_intl:
                with st.spinner("Traduc și sintetizez știrile internaționale în limba română..."):
                    intl_prompt = (
                        "Traduce în limba română titlurile știrilor internaționale recente din context și sintetizează într-o listă scurtă "
                        "impactul fiecăreia asupra pieței cerealelor și oleaginoaselor din România și Portul Constanța."
                    )
                    tr_ans = run_polycrisis_ai(
                        api_key=active_key,
                        question=intl_prompt,
                        bnr=bnr_data,
                        brm=brm_data,
                        mkt_sum=mkt_summary,
                        poly_scores=poly_scores,
                        top_corrs=top_corrs,
                        crop=selected_crop,
                        sim=sim_res,
                        news=intl_subset,
                    )
                    st.success(tr_ans)
        else:
            col_intl.info("Adaugă cheia gratuită Gemini API în meniul din stânga pentru traducerea automată în română a știrilor externe.")
    render_cards(col_intl, [n for n in filtered_news if n["scope"] == "Internațional"][:8])

# === TAB 5: ANALIST AI POLICRIZĂ ===
with t_ai:
    st.subheader("Analist AI Sistemic — Corelații, Port Constanța & Decizie Comercială")
    st.caption("Chatbot-ul are acces automat la cotațiile BRM/FOB Constanța, matricea de corelații, indicele Policriză și știrile zilei.")

    q1, q2, q3 = st.columns(3)
    quick_prompt = None
    if q1.button("🕸️ Ce lanț de crize lovește piața cerealelor azi?", use_container_width=True):
        quick_prompt = f"Explică pe baza știrilor naționale și internaționale de azi ce lanț de crize (geopolitică, energie, curs EUR/RON, climă) influențează prețul pentru {selected_crop} în Portul Constanța."
    if q2.button("⚓ Cum stă baza mea locală față de FOB Constanța?", use_container_width=True):
        quick_prompt = f"Analizează diferența dintre prețul meu din zona {selected_zone} ({local_spot} RON/t) și FOB Constanța ({fob_ref:.0f} RON/t) și spune-mi ce strategie de vânzare sau stocare recomanzi."
    if q3.button("🔗 Ce arată corelațiile cu petrolul și euro?", use_container_width=True):
        quick_prompt = f"Interpretează corelațiile reale dintre cereale, petrolul Brent, gaze și cursul EUR/RON pentru decizia mea de marketing la {selected_crop}."

    if "poly_chat" not in st.session_state:
        st.session_state.poly_chat = []

    for msg in st.session_state.poly_chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    typed = st.chat_input("Întreabă analistul ERP AGRICOL despre corelații, Port Constanța sau scenarii...")
    active_q = quick_prompt or typed

    if active_q:
        st.session_state.poly_chat.append({"role": "user", "content": active_q})
        with st.chat_message("user"):
            st.markdown(active_q)

        with st.chat_message("assistant"):
            with st.spinner("Corelez datele BRM, bursele, știrile și matricea Policriză..."):
                ans = run_polycrisis_ai(
                    api_key=active_key,
                    question=active_q,
                    bnr=bnr_data,
                    brm=brm_data,
                    mkt_sum=mkt_summary,
                    poly_scores=poly_scores,
                    top_corrs=top_corrs,
                    crop=selected_crop,
                    sim=sim_res,
                    news=news_items,
                )
                st.markdown(ans)
        st.session_state.poly_chat.append({"role": "assistant", "content": ans})
