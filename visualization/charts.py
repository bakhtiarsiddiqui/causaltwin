"""Chart builders kept separate from Streamlit rendering."""

import pandas as pd
import plotly.express as px


def trend_chart(data: pd.DataFrame):
    return px.line(data, x="time", y=["dust_accumulation", "ignition_risk", "hazard_index"], title="Simulated hazard signals")
