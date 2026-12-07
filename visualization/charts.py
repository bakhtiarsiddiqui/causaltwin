"""Chart builders kept separate from Streamlit rendering."""

import pandas as pd
import plotly.express as px


def trend_chart(data: pd.DataFrame):
    cols = ["dust_accumulation", "ignition_risk", "hazard_index"]
    if "dust_concentration" in data.columns:
        plot_df = data[["time", "dust_accumulation", "ignition_risk", "hazard_index"]].copy()
        plot_df["airborne_dust_norm (conc/150)"] = data["dust_concentration"] / 150.0
        cols = ["dust_accumulation", "airborne_dust_norm (conc/150)", "ignition_risk", "hazard_index"]
        return px.line(
            plot_df,
            x="time",
            y=cols,
            title="Simulated hazard & dust signals (settled dust vs normalized airborne concentration)",
        )
    return px.line(
        data,
        x="time",
        y=cols,
        title="Simulated hazard signals",
    )


def wave1_material_chart(data: pd.DataFrame):
    plot_df = data[["time", "raw_material_moisture", "particle_size_median", "dust_concentration"]].copy()
    plot_df["particle_size_scaled (um/10)"] = plot_df["particle_size_median"] / 10.0
    return px.line(
        plot_df,
        x="time",
        y=["raw_material_moisture", "particle_size_scaled (um/10)", "dust_concentration"],
        title="Simulated Wave 1 observed material & airborne dust signals",
    )


def recommendation_chart(recommendations):
    table = pd.DataFrame([
        {
            "intervention": ", ".join(f"{key}={value:.2f}" for key, value in item.changes.items()),
            "simulated incident rate": item.estimated_outcome_rate,
            "target met": item.meets_target,
        }
        for item in recommendations
    ])
    return px.bar(
        table,
        x="simulated incident rate",
        y="intervention",
        color="target met",
        orientation="h",
        title="Twin-ranked & synthetic-simulator-validated candidates",
    )


def noise_sensitivity_chart(noise_df: pd.DataFrame):
    df = noise_df.copy()
    df["sample_size"] = df["n_steps"].astype(str) + " steps"
    return px.line(
        df,
        x="noise",
        y="f1",
        color="sample_size",
        markers=True,
        title="Discovery F1 vs observation noise & sample size",
    )


def baseline_comparison_chart(baseline_df: pd.DataFrame):
    summary = baseline_df.groupby("method", as_index=False)[["precision", "recall", "f1"]].mean()
    return px.bar(
        summary,
        x="f1",
        y="method",
        orientation="h",
        title="Mean graph F1 across discovery & weak baselines",
    )
