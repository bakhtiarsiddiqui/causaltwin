"""Single-page Streamlit dashboard composed from independently testable helpers."""

from engine.baseline import fit_baseline
from engine.discovery import discover_graph
from engine.evaluation import score_graph
from simulator.core import simulate_observational_data
from simulator.ground_truth import TRUE_EDGES
from .causal_graph import graph_figure
from .charts import trend_chart


def render_dashboard(st) -> None:
    st.title("CausalTwin")
    st.caption("All data is simulated. This is not a reconstruction of any real incident.")
    steps = st.sidebar.slider("History length", 300, 5_000, 1_000, step=100)
    data = simulate_observational_data(n_steps=steps).data
    st.plotly_chart(trend_chart(data), use_container_width=True)
    baseline = fit_baseline(data)
    st.subheader("Predictive baseline - association only")
    st.bar_chart(baseline.feature_importance.head(8))
    discovered = discover_graph(data)
    metrics = score_graph(discovered.edges, set(TRUE_EDGES))
    st.subheader("Graph exploration")
    st.info(f"Method: {discovered.method}. {discovered.note}")
    st.plotly_chart(graph_figure(discovered.edges), use_container_width=True)
    st.write({"precision": metrics.precision, "recall": metrics.recall, "f1": metrics.f1})
