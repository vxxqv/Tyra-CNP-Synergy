#!/usr/bin/env python3
"""Dimensionless FGFR3--CNP combination model used for the YSJ article.

The script intentionally does not translate normalised treatment intensity into
clinical dose or predict height.  It produces pathway-level, hypothesis-
generating results only.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from scipy.integrate import solve_ivp


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
RESULT_DIR = ROOT / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 380300
GRID = np.linspace(0.0, 1.0, 21)


@dataclass(frozen=True)
class Params:
    # Receptor, cGMP, MAPK and STAT1 turnover constants (dimensionless time)
    k_f_on: float = 1.0
    k_f_off: float = 1.0
    k_g_basal: float = 1.0
    k_g_deg: float = 1.0
    k_m_off: float = 1.0
    k_s_act: float = 1.0
    k_s_off: float = 1.0

    # Treatment response functions
    i_max_t: float = 2.5
    k_t: float = 0.45
    n_t: float = 2.0
    a_max_c: float = 4.0
    k_c: float = 0.40
    n_c: float = 2.0

    # CNP/cGMP antagonism of MAPK and phenotype mapping
    alpha_g: float = 1.5
    w_m: float = 0.25
    w_s: float = 0.10
    h_m: float = 2.0
    h_s: float = 2.0
    k_m_p: float = 1.0
    k_s_p: float = 1.0
    h_x: float = 2.0
    k_x: float = 1.0

    # Structural variants: 0 in the main model
    beta_g: float = 0.0
    eta_feedback: float = 0.0


def hill(x: float | np.ndarray, maximum: float, half: float, slope: float):
    x = np.asarray(x)
    return maximum * x**slope / (half**slope + x**slope)


def tyra_inhibition(t: float, p: Params) -> float:
    return float(hill(t, p.i_max_t, p.k_t, p.n_t))


def cnp_activation(c: float, p: Params) -> float:
    return float(hill(c, p.a_max_c, p.k_c, p.n_c))


def k_m_act(p: Params) -> float:
    """Calibrate WT M=1, including the optional negative-feedback variant."""
    return (1.0 + p.alpha_g) * p.k_m_off * (1.0 + p.eta_feedback)


def steady_state(mu: float, t: float, c: float, p: Params) -> dict[str, float]:
    f = p.k_f_on * (1.0 + mu) / (p.k_f_off + tyra_inhibition(t, p))
    g = (p.k_g_basal + cnp_activation(c, p)) / p.k_g_deg
    q_m = k_m_act(p) * f / ((1.0 + p.alpha_g * g) * p.k_m_off)
    if p.eta_feedback > 0:
        # eta*M^2 + M - q = 0 is the positive steady-state solution.
        m = (-1.0 + np.sqrt(1.0 + 4.0 * p.eta_feedback * q_m)) / (
            2.0 * p.eta_feedback
        )
    else:
        m = q_m

    cnp_stat1_denom = 1.0 + p.beta_g * max(g - 1.0, 0.0)
    s = p.k_s_act * f / (p.k_s_off * cnp_stat1_denom)

    p_raw = 1.0 / (
        1.0
        + p.w_m * (m / p.k_m_p) ** p.h_m
        + p.w_s * (s / p.k_s_p) ** p.h_s
    )
    wt_raw = 1.0 / (1.0 + p.w_m + p.w_s)
    proliferation = p_raw / wt_raw

    x_raw = 1.0 / (1.0 + (m / p.k_x) ** p.h_x)
    wt_x_raw = 1.0 / (1.0 + (1.0 / p.k_x) ** p.h_x)
    matrix = x_raw / wt_x_raw
    return {"F": f, "G": g, "M": m, "S": s, "P": proliferation, "X": matrix}


def restoration(value: float, disease: float, healthy: float = 1.0) -> float:
    return (value - disease) / (healthy - disease)


def outcome(mu: float, t: float, c: float, p: Params) -> dict[str, float]:
    state = steady_state(mu, t, c, p)
    disease = steady_state(mu, 0.0, 0.0, p)
    rp = restoration(state["P"], disease["P"])
    rm = 1.0 - abs(state["M"] - 1.0) / abs(disease["M"] - 1.0)
    rs = 1.0 - abs(state["S"] - 1.0) / abs(disease["S"] - 1.0)
    state.update(
        {
            "R_P": rp,
            "E_P": float(np.clip(rp, 0.0, 1.0)),
            "R_M": rm,
            "R_S": rs,
            "R_total": 0.50 * rp + 0.30 * rm + 0.20 * rs,
        }
    )
    return state


def combination_grid(mu: float, p: Params, grid: np.ndarray = GRID) -> pd.DataFrame:
    single_t = {float(t): outcome(mu, float(t), 0.0, p)["E_P"] for t in grid}
    single_c = {float(c): outcome(mu, 0.0, float(c), p)["E_P"] for c in grid}
    records = []
    for t in grid:
        for c in grid:
            out = outcome(mu, float(t), float(c), p)
            e_t, e_c, e_tc = single_t[float(t)], single_c[float(c)], out["E_P"]
            expected = e_t + e_c - e_t * e_c
            out.update(
                {
                    "T": float(t),
                    "C": float(c),
                    "E_T": e_t,
                    "E_C": e_c,
                    "E_Bliss": expected,
                    "S_Bliss": e_tc - expected,
                    "S_HSA": e_tc - max(e_t, e_c),
                }
            )
            records.append(out)
    return pd.DataFrame(records)


def choose_combinations(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    both = df[(df["T"] > 0) & (df["C"] > 0)].copy()
    meaningful = both[both.R_P >= 0.50]
    max_synergy = meaningful.sort_values(
        ["S_Bliss", "R_P", "S_HSA"], ascending=False
    ).iloc[0]
    max_restore = both.sort_values(["R_P", "T", "C"], ascending=[False, True, True]).iloc[0]
    target = both[both.R_P >= 0.80].copy()
    target["total_intensity"] = target["T"] + target["C"]
    min_80 = target.sort_values(
        ["total_intensity", "T", "C"], ascending=[True, True, True]
    ).iloc[0]
    return {
        "max_synergy_with_50pct_restoration": max_synergy.to_dict(),
        "maximum_restoration": max_restore.to_dict(),
        "minimum_total_intensity_for_80pct_restoration": min_80.to_dict(),
    }


def rhs(_time: float, y: np.ndarray, mu: float, t: float, c: float, p: Params):
    f, g, m, s = y
    df = p.k_f_on * (1.0 + mu) - p.k_f_off * f - tyra_inhibition(t, p) * f
    dg = p.k_g_basal + cnp_activation(c, p) - p.k_g_deg * g
    dm = k_m_act(p) * f / (1.0 + p.alpha_g * g) - p.k_m_off * m * (
        1.0 + p.eta_feedback * m
    )
    ds = p.k_s_act * f / (1.0 + p.beta_g * max(g - 1.0, 0.0)) - p.k_s_off * s
    return [df, dg, dm, ds]


def time_course(mu: float, t: float, c: float, p: Params, y0=None):
    if y0 is None:
        d = steady_state(mu, 0.0, 0.0, p)
        y0 = [d["F"], d["G"], d["M"], d["S"]]
    sol = solve_ivp(
        rhs,
        (0.0, 20.0),
        y0,
        args=(mu, t, c, p),
        method="LSODA",
        rtol=1e-9,
        atol=1e-11,
        dense_output=True,
    )
    times = np.linspace(0.0, 20.0, 401)
    f, g, m, s = sol.sol(times)
    p_raw = 1.0 / (1.0 + p.w_m * m**p.h_m + p.w_s * s**p.h_s)
    wt_raw = 1.0 / (1.0 + p.w_m + p.w_s)
    return times, np.vstack([f, g, m, s, p_raw / wt_raw]).T


def numerical_validation(p: Params) -> dict[str, float]:
    cases = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.45, 0.40), (1.0, 1.0, 1.0)]
    errors = []
    for mu, t, c in cases:
        target = steady_state(mu, t, c, p)
        _, y = time_course(mu, t, c, p, y0=[0.25, 0.25, 0.25, 0.25])
        errors.extend(abs(y[-1, i] - target[k]) for i, k in enumerate(["F", "G", "M", "S"]))
    return {"maximum_analytic_vs_ode_error": float(max(errors))}


def severity_analysis(p: Params) -> pd.DataFrame:
    rows = []
    for mu in [0.50, 0.75, 1.00, 1.25, 1.50, 2.00]:
        df = combination_grid(mu, p)
        eligible = df[(df["T"] > 0) & (df["C"] > 0) & (df.R_P >= 0.50)]
        best = eligible.sort_values("S_Bliss", ascending=False).iloc[0]
        rows.append(
            {
                "mu": mu,
                "disease_P": steady_state(mu, 0, 0, p)["P"],
                "best_T": float(best["T"]),
                "best_C": float(best["C"]),
                "max_S_Bliss": float(best["S_Bliss"]),
                "R_P_at_best": float(best["R_P"]),
                "synergistic_fraction": float((df.S_Bliss > 0.05).mean()),
            }
        )
    return pd.DataFrame(rows)


UNCERTAIN_FIELDS = [
    "i_max_t",
    "k_t",
    "a_max_c",
    "k_c",
    "alpha_g",
    "w_m",
    "w_s",
    "h_m",
    "h_s",
]


def sample_params(base: Params, rng: np.random.Generator) -> Params:
    values = asdict(base)
    for field in UNCERTAIN_FIELDS:
        # Log-uniform sampling avoids favouring the upper end of the range.
        values[field] *= float(np.exp(rng.uniform(np.log(0.70), np.log(1.30))))
    return Params(**values)


def score_combo(mu: float, t: float, c: float, p: Params) -> dict[str, float]:
    combo = outcome(mu, t, c, p)
    et = outcome(mu, t, 0.0, p)["E_P"]
    ec = outcome(mu, 0.0, c, p)["E_P"]
    expected = et + ec - et * ec
    return {
        "R_P": combo["R_P"],
        "S_Bliss": combo["E_P"] - expected,
        "S_HSA": combo["E_P"] - max(et, ec),
    }


def monte_carlo(base: Params, t: float, c: float, n: int = 3000) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    attempts = 0
    while len(rows) < n and attempts < n * 5:
        attempts += 1
        p = sample_params(base, rng)
        disease = steady_state(1.0, 0.0, 0.0, p)
        # Retain biologically directional and non-degenerate disease phenotypes.
        if not (disease["M"] > 1 and disease["S"] > 1 and 0.30 < disease["P"] < 0.80):
            continue
        score = score_combo(1.0, t, c, p)
        score["disease_P"] = disease["P"]
        rows.append(score)
    result = pd.DataFrame(rows)
    result.attrs["attempts"] = attempts
    return result


def oat_sensitivity(base: Params, t: float, c: float) -> pd.DataFrame:
    rows = []
    baseline = score_combo(1.0, t, c, base)
    for field in UNCERTAIN_FIELDS:
        values = []
        for factor in [0.90, 1.10]:
            modified = replace(base, **{field: getattr(base, field) * factor})
            values.append(score_combo(1.0, t, c, modified))
        # Central elasticity using a 20% parameter span.
        for metric in ["R_P", "S_Bliss", "S_HSA"]:
            denom = baseline[metric] if abs(baseline[metric]) > 1e-9 else 1.0
            elasticity = ((values[1][metric] - values[0][metric]) / denom) / 0.20
            rows.append({"parameter": field, "metric": metric, "elasticity": elasticity})
    return pd.DataFrame(rows)


def structural_variants(t: float, c: float, p: Params) -> pd.DataFrame:
    variants = {
        "A: MAPK-only CNP action": p,
        "B: weak CNP–STAT1 action": replace(p, beta_g=0.10),
        "C: MAPK negative feedback": replace(p, eta_feedback=0.20),
    }
    rows = []
    for name, params in variants.items():
        score = score_combo(1.0, t, c, params)
        score["model"] = name
        rows.append(score)
    return pd.DataFrame(rows)


def setup_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def savefig(fig, name: str):
    fig.savefig(FIG_DIR / name, facecolor="white")
    plt.close(fig)


def figure_pathway():
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    boxes = {
        "FGFR3-G380R": (3.1, 4.7, "#E76F51"),
        "MAPK/ERK": (3.0, 2.8, "#F4A261"),
        "STAT1": (6.0, 2.8, "#E9C46A"),
        "CNP analogue\nNPR2–cGMP/PKG": (0.3, 2.8, "#2A9D8F"),
        "Chondrocyte proliferation\nand differentiation": (4.0, 0.7, "#457B9D"),
    }
    for label, (x, y, colour) in boxes.items():
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            color="white" if colour != "#E9C46A" else "black",
            weight="bold",
            bbox=dict(boxstyle="round,pad=0.55", fc=colour, ec="none"),
        )
    arrow = dict(arrowstyle="-|>", lw=2, color="#263238")
    inhibit = dict(arrowstyle="-[", lw=2.2, color="#9B2226")
    ax.annotate("", xy=(3.0, 3.25), xytext=(3.1, 4.3), arrowprops=arrow)
    ax.annotate("", xy=(6.0, 3.25), xytext=(3.7, 4.6), arrowprops=arrow)
    ax.annotate("", xy=(4.6, 1.25), xytext=(3.3, 2.4), arrowprops=inhibit)
    ax.annotate("", xy=(5.5, 1.25), xytext=(6.0, 2.4), arrowprops=inhibit)
    ax.annotate("", xy=(2.3, 3.0), xytext=(1.6, 3.0), arrowprops=inhibit)
    ax.text(2.0, 3.38, "opposes", ha="center", color="#9B2226")
    ax.text(6.8, 4.8, "TYRA-300", ha="center", weight="bold", color="#9B2226")
    ax.annotate("", xy=(3.9, 4.7), xytext=(6.2, 4.8), arrowprops=inhibit)
    ax.text(5.1, 5.55, "Receptor-level inhibition", ha="center", fontsize=8)
    ax.text(1.0, 4.1, "Downstream opposition", ha="center", fontsize=8)
    ax.set_title("Mechanistic architecture used in the dimensionless model", weight="bold")
    savefig(fig, "figure_1_pathway.png")


def figure_validation(p: Params, selected: tuple[float, float]):
    t_sel, c_sel = selected
    conditions = {
        "Untreated G380R": (0.0, 0.0, "#8D99AE"),
        "TYRA-300 only": (t_sel, 0.0, "#E76F51"),
        "CNP analogue only": (0.0, c_sel, "#2A9D8F"),
        "Combination": (t_sel, c_sel, "#264653"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharex=True)
    for label, (t, c, colour) in conditions.items():
        times, vals = time_course(1.0, t, c, p)
        axes[0].plot(times, vals[:, 2], label=label, color=colour, lw=2)
        axes[1].plot(times, vals[:, 4], label=label, color=colour, lw=2)
    for ax in axes:
        ax.axhline(1.0, color="black", lw=1, ls="--", label="Healthy reference")
        ax.set_xlabel("Dimensionless time after treatment")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Normalised MAPK/ERK activity")
    axes[1].set_ylabel("Normalised proliferation index")
    axes[0].set_title("A  MAPK/ERK response", loc="left", weight="bold")
    axes[1].set_title("B  Proliferation response", loc="left", weight="bold")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    savefig(fig, "figure_2_validation_timecourses.png")


def figure_single_agents(p: Params):
    rows = []
    for intensity in np.linspace(0, 1, 101):
        tyra = outcome(1.0, float(intensity), 0.0, p)
        cnp = outcome(1.0, 0.0, float(intensity), p)
        rows.extend(
            [
                {"intensity": intensity, "agent": "TYRA-300", **tyra},
                {"intensity": intensity, "agent": "CNP analogue", **cnp},
            ]
        )
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    colours = {"TYRA-300": "#E76F51", "CNP analogue": "#2A9D8F"}
    for agent, sub in df.groupby("agent"):
        axes[0].plot(sub.intensity, sub.R_P, color=colours[agent], lw=2.3, label=agent)
        axes[1].plot(sub.intensity, sub.M, color=colours[agent], lw=2.3, label=f"{agent}: MAPK")
        axes[1].plot(sub.intensity, sub.S, color=colours[agent], lw=1.6, ls="--", label=f"{agent}: STAT1")
    axes[0].axhline(1, color="black", lw=1, ls="--")
    axes[0].set_ylabel("Proliferation restoration, $R_P$")
    axes[1].set_ylabel("Normalised pathway activity")
    for ax in axes:
        ax.set_xlabel("Normalised treatment intensity")
        ax.grid(alpha=0.2)
    axes[0].set_title("A  Single-agent restoration", loc="left", weight="bold")
    axes[1].set_title("B  Pathway selectivity", loc="left", weight="bold")
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    savefig(fig, "figure_3_single_agent_curves.png")


def matrix(df: pd.DataFrame, value: str):
    return df.pivot(index="T", columns="C", values=value).sort_index(ascending=True).values


def figure_heatmaps(df: pd.DataFrame, selected: tuple[float, float]):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    extent = [0, 1, 0, 1]
    im0 = axes[0].imshow(
        matrix(df, "R_P"), origin="lower", extent=extent, aspect="auto", cmap="viridis", vmin=0, vmax=1.2
    )
    lim = max(abs(df.S_Bliss.min()), abs(df.S_Bliss.max()))
    im1 = axes[1].imshow(
        matrix(df, "S_Bliss"),
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim),
    )
    t_sel, c_sel = selected
    for ax in axes:
        ax.scatter(c_sel, t_sel, marker="*", s=120, color="white", edgecolor="black", lw=0.8)
        ax.set_xlabel("CNP-analogue intensity")
        ax.set_ylabel("TYRA-300 intensity")
    axes[0].set_title("A  Proliferation restoration", loc="left", weight="bold")
    axes[1].set_title("B  Bliss interaction score", loc="left", weight="bold")
    cb0 = fig.colorbar(im0, ax=axes[0], shrink=0.85)
    cb0.set_label("$R_P$")
    cb1 = fig.colorbar(im1, ax=axes[1], shrink=0.85)
    cb1.set_label("$S_{Bliss}$")
    fig.tight_layout()
    savefig(fig, "figure_4_combination_heatmaps.png")


def figure_severity(severity: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].plot(severity.mu, severity.max_S_Bliss, marker="o", lw=2, color="#9B2226")
    axes[0].axhline(0.05, color="black", lw=1, ls="--", label="Synergy threshold")
    axes[0].set_ylabel(r"Maximum $S_{Bliss}$" + "\n" + r"(with $R_P\geq0.50$)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].plot(severity.mu, severity.best_T, marker="o", lw=2, color="#E76F51", label="TYRA-300")
    axes[1].plot(severity.mu, severity.best_C, marker="s", lw=2, color="#2A9D8F", label="CNP analogue")
    axes[1].set_ylabel("Intensity at maximum synergy")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.set_xlabel("FGFR3 overactivation parameter, $\\mu$")
        ax.grid(alpha=0.2)
    axes[0].set_title("A  Synergy by disease severity", loc="left", weight="bold")
    axes[1].set_title("B  Location of the optimum", loc="left", weight="bold")
    fig.tight_layout()
    savefig(fig, "figure_5_mutation_severity.png")


def figure_uncertainty_sensitivity(mc: pd.DataFrame, sens: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0))
    axes[0].hist(mc.S_Bliss, bins=35, color="#457B9D", edgecolor="white", alpha=0.95)
    axes[0].axvline(0.05, color="#9B2226", lw=1.5, ls="--", label="Synergy threshold")
    axes[0].axvline(mc.S_Bliss.median(), color="black", lw=1.5, label="Median")
    axes[0].set_xlabel("Bliss interaction score")
    axes[0].set_ylabel("Accepted parameter sets")
    axes[0].legend(frameon=False, fontsize=8)
    sub = sens[sens.metric == "S_Bliss"].copy()
    sub["abs"] = sub.elasticity.abs()
    sub = sub.sort_values("abs", ascending=True).tail(7)
    labels = {
        "i_max_t": "$I_{max,T}$",
        "k_t": "$K_T$",
        "a_max_c": "$A_{max,C}$",
        "k_c": "$K_C$",
        "alpha_g": "$\\alpha_G$",
        "w_m": "$w_M$",
        "w_s": "$w_S$",
        "h_m": "$h_M$",
        "h_s": "$h_S$",
    }
    colours = np.where(sub.elasticity >= 0, "#2A9D8F", "#E76F51")
    axes[1].barh([labels[x] for x in sub.parameter], sub.elasticity, color=colours)
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set_xlabel("Local elasticity of $S_{Bliss}$")
    axes[0].set_title("A  Monte Carlo uncertainty", loc="left", weight="bold")
    axes[1].set_title("B  One-at-a-time sensitivity", loc="left", weight="bold")
    fig.tight_layout()
    savefig(fig, "figure_6_uncertainty_sensitivity.png")


def main():
    setup_style()
    p = Params()
    healthy = steady_state(0.0, 0.0, 0.0, p)
    disease = steady_state(1.0, 0.0, 0.0, p)
    df = combination_grid(1.0, p)
    choices = choose_combinations(df)
    selected_row = choices["max_synergy_with_50pct_restoration"]
    selected = (float(selected_row["T"]), float(selected_row["C"]))

    severity = severity_analysis(p)
    mc = monte_carlo(p, *selected)
    sens = oat_sensitivity(p, *selected)
    variants = structural_variants(*selected, p)
    validation = numerical_validation(p)

    fine_df = combination_grid(1.0, p, np.linspace(0, 1, 51))
    fine_best = choose_combinations(fine_df)["max_synergy_with_50pct_restoration"]
    validation.update(
        {
            "coarse_max_synergy": selected_row["S_Bliss"],
            "fine_max_synergy": fine_best["S_Bliss"],
            "coarse_selected_T": selected[0],
            "coarse_selected_C": selected[1],
            "fine_selected_T": fine_best["T"],
            "fine_selected_C": fine_best["C"],
        }
    )

    df.to_csv(RESULT_DIR / "combination_matrix_21x21.csv", index=False)
    severity.to_csv(RESULT_DIR / "mutation_severity.csv", index=False)
    mc.to_csv(RESULT_DIR / "monte_carlo_selected_combination.csv", index=False)
    sens.to_csv(RESULT_DIR / "oat_sensitivity.csv", index=False)
    variants.to_csv(RESULT_DIR / "structural_variants.csv", index=False)

    summary = {
        "seed": SEED,
        "parameters": asdict(p),
        "healthy_state": healthy,
        "disease_state": disease,
        "choices": choices,
        "selected_combination": {"T": selected[0], "C": selected[1]},
        "selected_score": score_combo(1.0, *selected, p),
        "grid_summary": {
            "n_combinations": len(df),
            "synergistic_n": int((df.S_Bliss > 0.05).sum()),
            "additive_n": int(((df.S_Bliss >= -0.05) & (df.S_Bliss <= 0.05)).sum()),
            "antagonistic_n": int((df.S_Bliss < -0.05).sum()),
            "hsa_positive_n": int((df.S_HSA > 0).sum()),
            "max_bliss": float(df.S_Bliss.max()),
            "min_bliss": float(df.S_Bliss.min()),
        },
        "monte_carlo": {
            "accepted": len(mc),
            "attempts": mc.attrs.get("attempts"),
            "median_S_Bliss": float(mc.S_Bliss.median()),
            "q025_S_Bliss": float(mc.S_Bliss.quantile(0.025)),
            "q975_S_Bliss": float(mc.S_Bliss.quantile(0.975)),
            "synergistic_fraction": float((mc.S_Bliss > 0.05).mean()),
            "additive_fraction": float(((mc.S_Bliss >= -0.05) & (mc.S_Bliss <= 0.05)).mean()),
            "antagonistic_fraction": float((mc.S_Bliss < -0.05).mean()),
            "median_R_P": float(mc.R_P.median()),
            "q025_R_P": float(mc.R_P.quantile(0.025)),
            "q975_R_P": float(mc.R_P.quantile(0.975)),
        },
        "structural_variants": variants.to_dict(orient="records"),
        "numerical_validation": validation,
    }
    (RESULT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    figure_pathway()
    figure_validation(p, selected)
    figure_single_agents(p)
    figure_heatmaps(df, selected)
    figure_severity(severity)
    figure_uncertainty_sensitivity(mc, sens)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
