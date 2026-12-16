"""
ERP AGRICOL — Motor sistemic de analiză Policriză (inspirat din modelul Polycrisis):
- Calculul Indicelui Compozit de Stres Agro-Policriză (efect multiplicativ, nu doar aditiv)
- Rețeaua de contagiune cauzală între cei 6 piloni -> Port Constanța -> Marja Fermei
- Matricea reală de corelații Pearson (r) între burse, energie, valută și FOB Constanța
- Simulatorul de scenarii compuse (A x B x C) cu prag de rentabilitate al stocării g*
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

PILLAR_ORDER = [
    "Geopolitică & Marea Neagră",
    "Energie & Inputuri",
    "Macro & Valutar (EUR/RON)",
    "Climă & Recolte",
    "Logistică & Port Constanța",
    "Politici UE & Comerț",
]

PILLAR_WEIGHTS = {
    "Geopolitică & Marea Neagră": 0.22,
    "Energie & Inputuri": 0.18,
    "Macro & Valutar (EUR/RON)": 0.16,
    "Climă & Recolte": 0.18,
    "Logistică & Port Constanța": 0.15,
    "Politici UE & Comerț": 0.11,
}

# Conexiuni cauzale structurale (sursă, destinație, intensitate transmisie 0..1, mecanism)
CAUSAL_EDGES = [
    ("Geopolitică & Marea Neagră", "Logistică & Port Constanța", 0.90, "Risc naval, prime asigurare, congestie portuară"),
    ("Geopolitică & Marea Neagră", "Energie & Inputuri", 0.85, "Șocuri petrol/gaze → scumpire motorină și azot"),
    ("Geopolitică & Marea Neagră", "Politici UE & Comerț", 0.72, "Sancțiuni, coridoare de tranzit, cote vamale"),
    ("Energie & Inputuri", "Macro & Valutar (EUR/RON)", 0.65, "Inflație importată și presiune pe dobânzi"),
    ("Energie & Inputuri", "Marja Netă Fermă", 0.88, "Creștere directă cost/ha la motorină și îngrășăminte"),
    ("Climă & Recolte", "FOB Constanța & Burse", 0.92, "Secetă regională → deficit ofertă și raliu prețuri"),
    ("Logistică & Port Constanța", "FOB Constanța & Burse", 0.86, "Lărgire/îngustare bază locală față de export"),
    ("Macro & Valutar (EUR/RON)", "FOB Constanța & Burse", 0.78, "Transmisie directă a cursului EUR/RON în prețul intern"),
    ("Macro & Valutar (EUR/RON)", "Marja Netă Fermă", 0.74, "Cost finanțare stocuri (capital de lucru)"),
    ("Politici UE & Comerț", "FOB Constanța & Burse", 0.68, "Fluxuri import/export și paritate competitivă"),
    ("FOB Constanța & Burse", "Marja Netă Fermă", 0.95, "Impact direct în venitul/ha și decizia de stocare"),
]

CROP_PARAMS = {
    "Grâu de panificație": {
        "yield_t_ha": 5.8,
        "input_cost_ron_ha": 4300.0,
        "energy_cost_share": 0.42,
        "monthly_shrinkage_pct": 0.10,
        "drying_ron_t": 0.0,
        "cf_3rd": 19.0,
        "cv_3rd": 9.0,
        "cf_own": 5.0,
        "cv_own": 4.0,
    },
    "Porumb boabe": {
        "yield_t_ha": 7.5,
        "input_cost_ron_ha": 5100.0,
        "energy_cost_share": 0.45,
        "monthly_shrinkage_pct": 0.15,
        "drying_ron_t": 54.0,
        "cf_3rd": 18.6,
        "cv_3rd": 9.0,
        "cf_own": 5.0,
        "cv_own": 4.0,
    },
    "Floarea-soarelui": {
        "yield_t_ha": 2.9,
        "input_cost_ron_ha": 4100.0,
        "energy_cost_share": 0.38,
        "monthly_shrinkage_pct": 0.20,
        "drying_ron_t": 0.0,
        "cf_3rd": 25.8,
        "cv_3rd": 9.0,
        "cf_own": 5.0,
        "cv_own": 4.0,
    },
    "Rapiță": {
        "yield_t_ha": 3.2,
        "input_cost_ron_ha": 4800.0,
        "energy_cost_share": 0.44,
        "monthly_shrinkage_pct": 0.15,
        "drying_ron_t": 0.0,
        "cf_3rd": 25.3,
        "cv_3rd": 9.0,
        "cf_own": 5.0,
        "cv_own": 4.0,
    },
}

POLYCRISIS_PRESETS = {
    "Scenariu Personalizat (din slidere)": None,
    "🔥 Escaladare Marea Neagră + Șoc Energie": {
        "ext_price_pct": 14.0,
        "fob_basis_pct": -4.0,
        "fx_pct": 3.5,
        "energy_input_pct": 18.0,
        "storage_months": 6,
    },
    "☀️ Secetă Severă + Depreciere Leu (EUR ↑)": {
        "ext_price_pct": 18.0,
        "fob_basis_pct": 3.0,
        "fx_pct": 4.5,
        "energy_input_pct": 6.0,
        "storage_months": 6,
    },
    "📉 Recoltă Globală Record + Presiune Importuri": {
        "ext_price_pct": -14.0,
        "fob_basis_pct": -5.0,
        "fx_pct": 0.5,
        "energy_input_pct": -3.0,
        "storage_months": 6,
    },
    "⚖️ Piață Stabilă (Sezonalitate Normală)": {
        "ext_price_pct": 8.0,
        "fob_basis_pct": 1.0,
        "fx_pct": 1.0,
        "energy_input_pct": 2.0,
        "storage_months": 6,
    },
}


def compute_polycrisis_scores(
    news_items: List[Dict[str, Any]],
    market_summary: Dict[str, Any],
    bnr_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Calculează scorurile de stres (0–100) pe cei 6 piloni + Indicele Compozit Policriză."""
    pillar_scores: Dict[str, float] = {}

    for p in PILLAR_ORDER:
        p_news = [n for n in news_items if p in n.get("pillars_all", [n.get("pillar")])]
        if p_news:
            avg_sev = float(np.mean([n["severity"] for n in p_news]))
            vol_boost = min(22.0, len(p_news) * 3.5)
            base_score = min(92.0, avg_sev * 0.72 + vol_boost)
        else:
            base_score = 32.0
        pillar_scores[p] = round(base_score, 1)

    # Ajustare cu semnalele reale din piețe (volatilitate prețuri, petrol, gaze, curs EUR)
    brent_vol = min(20.0, abs(market_summary.get("brent_chg", 0.0)) * 4.0)
    gas_vol = min(15.0, abs(market_summary.get("natgas_chg", 0.0)) * 2.5)
    pillar_scores["Energie & Inputuri"] = round(min(98.0, pillar_scores["Energie & Inputuri"] + brent_vol * 0.5 + gas_vol * 0.4), 1)

    fx_vol = min(20.0, abs(bnr_data.get("eur_delta_pct", 0.0)) * 18.0)
    pillar_scores["Macro & Valutar (EUR/RON)"] = round(min(98.0, pillar_scores["Macro & Valutar (EUR/RON)"] + fx_vol), 1)

    grain_vol = min(18.0, (abs(market_summary.get("wheat_chg", 0.0)) + abs(market_summary.get("corn_chg", 0.0))) * 3.0)
    pillar_scores["Logistică & Port Constanța"] = round(min(98.0, pillar_scores["Logistică & Port Constanța"] + grain_vol * 0.6), 1)

    # Indice compozit ponderat + factor multiplicativ de contagiune (când >=3 piloni sunt >55)
    weighted_avg = sum(pillar_scores[p] * PILLAR_WEIGHTS[p] for p in PILLAR_ORDER)
    elevated_count = sum(1 for p in PILLAR_ORDER if pillar_scores[p] >= 55.0)
    compounding_bonus = max(0, elevated_count - 1) * 3.2
    composite = round(min(99.0, weighted_avg + compounding_bonus), 1)

    if composite >= 70:
        regime = "Critic / Contagiune Activă"
        color = "#EF4444"
    elif composite >= 52:
        regime = "Tensiune Ridicată"
        color = "#F59E0B"
    elif composite >= 36:
        regime = "Vigilant / Volatilitate Moderată"
        color = "#38BDF8"
    else:
        regime = "Stabil"
        color = "#22C55E"

    return {
        "pillar_scores": pillar_scores,
        "composite": composite,
        "elevated_count": elevated_count,
        "regime": regime,
        "color": color,
    }


def compute_correlations(history_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Calculează matricea reală de corelații Pearson pe randamentele zilnice (și niveluri)."""
    corr = history_df.corr(method="pearson").round(2)
    cols = list(corr.columns)
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r_val = float(corr.iloc[i, j])
            pairs.append(
                {
                    "Pereche": f"{cols[i]} ↔ {cols[j]}",
                    "Corelație (r)": r_val,
                    "Intensitate": "Foarte puternică" if abs(r_val) >= 0.7 else ("Moderată" if abs(r_val) >= 0.4 else "Slabă"),
                    "Sens": "Pozitivă (evoluează împreună) ↑↑" if r_val >= 0 else "Inversă (evoluează opus) ↑↓",
                }
            )
    pairs.sort(key=lambda x: abs(x["Corelație (r)"]), reverse=True)
    return corr, pairs


def build_polycrisis_network_figure(pillar_scores: Dict[str, float], composite: float) -> go.Figure:
    """Construiește graficul interactiv al Rețelei Agro-Policriză (stil Cascade / Polycrisis Dashboard)."""
    # Poziționare curată: 6 piloni externi în semicerc + 2 noduri centrale de impact agricol
    positions = {
        "Geopolitică & Marea Neagră": (-1.35, 0.95),
        "Energie & Inputuri": (-1.50, -0.10),
        "Macro & Valutar (EUR/RON)": (-1.15, -1.00),
        "Climă & Recolte": (0.10, 1.15),
        "Logistică & Port Constanța": (-0.25, 0.30),
        "Politici UE & Comerț": (0.25, -1.05),
        "FOB Constanța & Burse": (0.75, 0.15),
        "Marja Netă Fermă": (1.55, -0.20),
    }

    node_scores = dict(pillar_scores)
    node_scores["FOB Constanța & Burse"] = round(
        0.4 * pillar_scores["Logistică & Port Constanța"]
        + 0.35 * pillar_scores["Climă & Recolte"]
        + 0.25 * pillar_scores["Macro & Valutar (EUR/RON)"],
        1,
    )
    node_scores["Marja Netă Fermă"] = composite

    fig = go.Figure()

    # Desenăm muchiile cauzale
    for src, dst, weight, desc in CAUSAL_EDGES:
        x0, y0 = positions[src]
        x1, y1 = positions[dst]
        avg_stress = (node_scores[src] + node_scores[dst]) / 2.0
        line_color = "rgba(239, 68, 68, 0.65)" if avg_stress >= 60 else (
            "rgba(245, 158, 11, 0.55)" if avg_stress >= 45 else "rgba(56, 189, 248, 0.45)"
        )
        fig.add_trace(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(width=1.5 + weight * 3.0, color=line_color),
                hoverinfo="text",
                text=f"{src} → {dst}<br>Transmisie: {int(weight*100)}%<br>{desc}",
                showlegend=False,
            )
        )

    # Desenăm nodurile
    xs, ys, sizes, colors, labels, hovers = [], [], [], [], [], []
    for name, (x, y) in positions.items():
        sc = node_scores[name]
        xs.append(x)
        ys.append(y)
        is_target = name in ("FOB Constanța & Burse", "Marja Netă Fermă")
        sizes.append(48 if is_target else 30 + sc * 0.24)
        if sc >= 65:
            c = "#DC2626"
        elif sc >= 50:
            c = "#D97706"
        elif sc >= 38:
            c = "#0284C7"
        else:
            c = "#16A34A"
        colors.append(c)
        labels.append(f"<b>{name}</b><br>{sc:.0f}/100")
        hovers.append(f"<b>{name}</b><br>Indice Stres: {sc:.1f}/100")

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            marker=dict(size=sizes, color=colors, line=dict(width=2.5, color="#F8FAFC")),
            text=labels,
            textposition="bottom center",
            textfont=dict(size=11, color="#E2E8F0"),
            hovertext=hovers,
            hoverinfo="text",
            showlegend=False,
        )
    )

    fig.update_layout(
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0F172A",
        height=470,
        margin=dict(l=20, r=20, t=25, b=25),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.95, 2.05]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.45, 1.50]),
    )
    return fig


def simulate_polycrisis_scenario(
    crop: str,
    area_ha: float,
    yield_t_ha: float,
    local_spot_ron_t: float,
    fob_constanta_ron_t: float,
    storage_months: int,
    storage_type: str,
    ext_price_pct: float,
    fob_basis_pct: float,
    fx_pct: float,
    energy_input_pct: float,
    annual_capital_rate_pct: float = 9.0,
) -> Dict[str, Any]:
    """
    Simulator compus (A x B x C) care combină:
    - Transmisia bursei externe + ajustarea bazei FOB Constanța + variația cursului EUR/RON
    - Costul complet al stocării (explicit + scăzământ + oportunitate capital) + prag g*
    - Impactul șocului energetic asupra costului inputurilor pentru campania următoare
    """
    p = CROP_PARAMS[crop]
    q0 = area_ha * yield_t_ha
    vb0 = q0 * local_spot_ron_t

    delta = p["monthly_shrinkage_pct"] / 100.0
    r_m = (1.0 + annual_capital_rate_pct / 100.0) ** (1.0 / 12.0) - 1.0
    cf = p["cf_own"] if storage_type == "Depozit propriu (cost marginal)" else p["cf_3rd"]
    cv = p["cv_own"] if storage_type == "Depozit propriu (cost marginal)" else p["cv_3rd"]
    drying = p["drying_ron_t"] if storage_months > 0 else 0.0

    # Efect multiplicativ pe prețul de valorificare: Bursă Externă × Curs EUR/RON × Ajustare Bază FOB
    price_mult = (1.0 + ext_price_pct / 100.0) * (1.0 + fx_pct / 100.0) * (1.0 + fob_basis_pct / 100.0)
    sim_local_price = local_spot_ron_t * price_mult
    sim_fob_price = fob_constanta_ron_t * (1.0 + ext_price_pct / 100.0) * (1.0 + fx_pct / 100.0)

    if storage_months == 0:
        qt = q0
        phys_cost = 0.0
        cap_cost = 0.0
        shrink_ron = 0.0
        be_price = local_spot_ron_t
        be_pct = 0.0
    else:
        qt = q0 * ((1.0 - delta) ** storage_months)
        phys_cost = q0 * (cf + cv * storage_months + drying)
        cap_cost = vb0 * (((1.0 + r_m) ** storage_months) - 1.0)
        shrink_ron = (q0 - qt) * local_spot_ron_t
        be_price = (local_spot_ron_t * ((1.0 + r_m) ** storage_months) + cf + cv * storage_months + drying) / ((1.0 - delta) ** storage_months)
        be_pct = ((be_price / local_spot_ron_t) - 1.0) * 100.0

    vbt = qt * sim_local_price
    storage_net_ron = vbt - vb0 - phys_cost - cap_cost

    # Impactul șocului de energie/îngrășăminte asupra costurilor de producție pe campanie
    energy_extra_cost_ha = p["input_cost_ron_ha"] * p["energy_cost_share"] * (energy_input_pct / 100.0)
    energy_extra_cost_total = energy_extra_cost_ha * area_ha

    # Efect combinat Policriză (arbitraj comercial − șoc inputuri)
    polycrisis_combined_net = storage_net_ron - energy_extra_cost_total

    return {
        "q0_t": round(q0, 1),
        "qt_t": round(qt, 1),
        "vb0_ron": round(vb0, 0),
        "vbt_ron": round(vbt, 0),
        "sim_local_price_ron_t": round(sim_local_price, 1),
        "sim_fob_price_ron_t": round(sim_fob_price, 1),
        "breakeven_price_ron_t": round(be_price, 1),
        "breakeven_pct": round(be_pct, 2),
        "storage_burden_ron": round(phys_cost + cap_cost + shrink_ron, 0),
        "storage_net_ron": round(storage_net_ron, 0),
        "storage_net_ron_t": round(storage_net_ron / q0, 1) if q0 > 0 else 0.0,
        "energy_extra_cost_total": round(energy_extra_cost_total, 0),
        "energy_extra_cost_ha": round(energy_extra_cost_ha, 1),
        "polycrisis_combined_net": round(polycrisis_combined_net, 0),
        "polycrisis_combined_ha": round(polycrisis_combined_net / area_ha, 1) if area_ha > 0 else 0.0,
    }
