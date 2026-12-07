from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t

from engine.discovery import DiscoveryResult, discover_graph
from engine.interventions import InterventionEstimate, compare_paired_interventions
from engine.mechanisms import CausalMechanismTwin, fit_causal_twin
from engine.recommender import (
    apply_terminal_outcome_constraint,
    evaluate_candidates_with_twin,
    evaluate_twin_calibration,
    find_minimum_effective,
    recommend,
    summarize_twin_calibration,
    validate_candidate_with_simulator,
)
from simulator.core import SimulatorConfig, simulate_observational_data


def _fit_pcmci_twin(seed: int = 100, n_steps: int = 800) -> tuple[CausalMechanismTwin, DiscoveryResult, pd.DataFrame]:
    obs = simulate_observational_data(seed=seed, n_steps=n_steps).data
    discovered = discover_graph(obs, bootstrap_runs=0)
    edges = set(discovered.edges)
    lags = dict(discovered.lags_by_edge)
    for u, v in discovered.undirected_edges:
        if v == "explosion":
            edges.add((u, "explosion"))
            lags.setdefault((u, "explosion"), (0,))
        elif u == "explosion":
            edges.add((v, "explosion"))
            lags.setdefault((v, "explosion"), (0,))
    twin = fit_causal_twin(obs, edges, lags)
    return twin, discovered, obs


def test_twin_candidate_evaluation_never_calls_simulator(monkeypatch):
    twin, _, _ = _fit_pcmci_twin(seed=100, n_steps=700)

    def _forbid(*args, **kwargs):
        raise AssertionError("Simulator must not be invoked during learned-twin candidate evaluation.")

    import simulator.core as sim_core
    import engine.recommender as rec_mod

    monkeypatch.setattr(sim_core, "simulate_intervention", _forbid)
    monkeypatch.setattr(sim_core, "simulate_observational_data", _forbid)
    monkeypatch.setattr(rec_mod, "estimate_effect", _forbid)

    candidates = [{"cleaning_frequency": 0.9}, {"cleaning_frequency": 0.1}]
    twin_base, ranked = evaluate_candidates_with_twin(
        twin,
        candidates,
        target_rate=0.05,
        n_simulations=5,
        n_steps=200,
        seed=519,
    )
    assert twin_base > 0.0
    assert len(ranked) == 2
    assert ranked[0].changes == {"cleaning_frequency": 0.9}
    assert ranked[0].twin_predicted_rate < ranked[1].twin_predicted_rate
    assert ranked[0].twin_rank == 0
    assert ranked[1].twin_rank == 1

    twin_only_recs = recommend(
        ["cleaning_frequency"],
        target_rate=0.05,
        n_simulations=4,
        n_steps=180,
        seed=519,
        twin=twin,
        validate_with_simulator=False,
    )
    assert twin_only_recs
    assert all(r.validation_status == "twin_only_unvalidated" for r in twin_only_recs)
    assert all(r.simulator_validated_rate is None for r in twin_only_recs)


def test_paired_crn_comparison_exact_statistics_and_unpaired_fallback():
    base = InterventionEstimate(
        intervention={},
        outcome_rate=0.14,
        samples=pd.Series([0.10, 0.12, 0.16, 0.18]),
        confidence_interval=(0.10, 0.18),
        downstream_means=pd.Series(dtype=float),
        evaluation_seeds=(19, 20, 21, 22),
    )
    prop = InterventionEstimate(
        intervention={"cleaning_frequency": 0.9},
        outcome_rate=0.04,
        samples=pd.Series([0.02, 0.03, 0.06, 0.05]),
        confidence_interval=(0.02, 0.06),
        downstream_means=pd.Series(dtype=float),
        evaluation_seeds=(19, 20, 21, 22),
    )
    paired = compare_paired_interventions(base, prop, paired=True)
    expected_diffs = np.array([0.08, 0.09, 0.10, 0.13])
    expected_se = float(np.std(expected_diffs, ddof=1) / np.sqrt(4))
    t_crit = float(student_t.ppf(0.975, df=3))
    assert paired.paired is True
    assert paired.uncertainty_method == "paired_crn_student_t_interval"
    assert paired.n_evaluation_seeds == 4
    assert paired.evaluation_seeds == (19, 20, 21, 22)
    assert np.allclose(paired.paired_differences, expected_diffs)
    assert np.isclose(paired.mean_risk_reduction, 0.10)
    assert np.isclose(paired.mean_reduction_se, expected_se)
    assert np.isclose(paired.mean_reduction_ci[0], 0.10 - t_crit * expected_se)
    assert np.isclose(paired.mean_reduction_ci[1], 0.10 + t_crit * expected_se)

    unpaired = compare_paired_interventions(base, prop, paired=False)
    assert unpaired.paired is False
    assert unpaired.uncertainty_method == "unpaired_welch_t_interval"
    assert unpaired.paired_differences == ()
    assert unpaired.mean_reduction_se > paired.mean_reduction_se

    # Equal sample counts without seed metadata must NOT infer CRN pairing.
    no_seed_base = InterventionEstimate(
        intervention={},
        outcome_rate=0.14,
        samples=pd.Series([0.10, 0.12, 0.16, 0.18]),
        confidence_interval=(0.10, 0.18),
        downstream_means=pd.Series(dtype=float),
    )
    no_seed_prop = InterventionEstimate(
        intervention={"cleaning_frequency": 0.9},
        outcome_rate=0.04,
        samples=pd.Series([0.02, 0.03, 0.06, 0.05]),
        confidence_interval=(0.02, 0.06),
        downstream_means=pd.Series(dtype=float),
    )
    inferred_blocked = compare_paired_interventions(no_seed_base, no_seed_prop, paired=True)
    assert inferred_blocked.paired is False
    assert inferred_blocked.uncertainty_method == "unpaired_welch_t_interval"

    # Equal sample counts with different seeds -> Welch fallback.
    diff_seed_prop = InterventionEstimate(
        intervention={"cleaning_frequency": 0.9},
        outcome_rate=0.04,
        samples=pd.Series([0.02, 0.03, 0.06, 0.05]),
        confidence_interval=(0.02, 0.06),
        downstream_means=pd.Series(dtype=float),
        evaluation_seeds=(99, 100, 101, 102),
    )
    diff_seeds_res = compare_paired_interventions(base, diff_seed_prop, paired=True)
    assert diff_seeds_res.paired is False
    assert diff_seeds_res.uncertainty_method == "unpaired_welch_t_interval"
    assert "differ" in (diff_seeds_res.pairing_note or "").lower()

    # Same seed set in different order -> Welch fallback (no silent pairing).
    reordered_prop = InterventionEstimate(
        intervention={"cleaning_frequency": 0.9},
        outcome_rate=0.04,
        samples=pd.Series([0.05, 0.06, 0.03, 0.02]),
        confidence_interval=(0.02, 0.06),
        downstream_means=pd.Series(dtype=float),
        evaluation_seeds=(22, 21, 20, 19),
    )
    reordered_res = compare_paired_interventions(base, reordered_prop, paired=True)
    assert reordered_res.paired is False
    assert reordered_res.uncertainty_method == "unpaired_welch_t_interval"
    assert "ordering" in (reordered_res.pairing_note or "").lower()

    # Inconsistent seed metadata -> explicit ValueError.
    bad_len_est = InterventionEstimate(
        intervention={},
        outcome_rate=0.14,
        samples=pd.Series([0.10, 0.12, 0.16, 0.18]),
        confidence_interval=(0.10, 0.18),
        downstream_means=pd.Series(dtype=float),
        evaluation_seeds=(19, 20),
    )
    with pytest.raises(ValueError, match="Inconsistent seed metadata"):
        compare_paired_interventions(bad_len_est, prop, paired=True)
    with pytest.raises(ValueError, match="Inconsistent seed metadata"):
        compare_paired_interventions(base, prop, paired=True, evaluation_seeds=(1, 2, 3, 4))

    # Fewer than 2 samples -> explicit None SE and CI (no fabricated zero-width certainty).
    single = InterventionEstimate(
        intervention={},
        outcome_rate=0.10,
        samples=pd.Series([0.10]),
        confidence_interval=(0.10, 0.10),
        downstream_means=pd.Series(dtype=float),
        evaluation_seeds=(19,),
    )
    assert single.mean_standard_error is None
    assert single.mean_effect_interval is None
    insufficient = compare_paired_interventions(single, single, paired=True)
    assert insufficient.uncertainty_method == "insufficient_samples"
    assert insufficient.n_evaluation_seeds == 1
    assert insufficient.mean_reduction_se is None
    assert insufficient.mean_reduction_ci is None


def test_independent_simulator_validation_separates_twin_and_simulator_metrics():
    twin, discovered, _ = _fit_pcmci_twin(seed=100, n_steps=700)
    edges_before = set(twin.effective_edges)
    assumptions_before = dict(twin.assumptions)

    result = find_minimum_effective(
        ["cleaning_frequency"],
        target_rate=0.05,
        n_simulations=5,
        n_steps=200,
        seed=41,
        twin=twin,
        discovery_result=discovered,
    )
    assert twin.effective_edges == edges_before
    assert twin.assumptions == assumptions_before
    assert not result.abstained
    assert result.evaluation_seeds == (41, 42, 43, 44, 45)
    assert result.recommendation is not None

    rec = result.recommendation
    assert rec.meets_target is True
    assert rec.validation_status == "validated_beneficial"
    assert rec.twin_predicted_rate is not None
    assert rec.simulator_validated_rate is not None
    assert rec.prediction_error == pytest.approx(abs(rec.twin_predicted_rate - rec.simulator_validated_rate))
    assert rec.paired_reduction_se is not None
    assert rec.paired_reduction_ci is not None
    assert rec.paired_reduction_ci[0] > 0.0
    assert rec.uncertainty_method == "paired_crn_student_t_interval"
    assert rec.n_evaluation_seeds == 5
    assert rec.evaluation_seeds == (41, 42, 43, 44, 45)


def test_safety_gate_rejects_harmful_and_zero_effect_interventions():
    twin, _, _ = _fit_pcmci_twin(seed=100, n_steps=700)
    _, preds = evaluate_candidates_with_twin(
        twin,
        [{"cleaning_frequency": 0.1}, {"cleaning_frequency": 0.9}],
        target_rate=0.05,
        n_simulations=5,
        n_steps=200,
        seed=519,
    )
    harmful_pred = next(p for p in preds if p.changes == {"cleaning_frequency": 0.1})
    beneficial_pred = next(p for p in preds if p.changes == {"cleaning_frequency": 0.9})

    sim_base = InterventionEstimate(
        intervention={},
        outcome_rate=0.10,
        samples=pd.Series([0.08, 0.10, 0.11, 0.09, 0.12]),
        confidence_interval=(0.08, 0.12),
        downstream_means=pd.Series(dtype=float),
        evaluation_seeds=(41, 42, 43, 44, 45),
    )
    harmful_sim = InterventionEstimate(
        intervention={"cleaning_frequency": 0.1},
        outcome_rate=0.50,
        samples=pd.Series([0.46, 0.50, 0.52, 0.49, 0.53]),
        confidence_interval=(0.46, 0.53),
        downstream_means=pd.Series(dtype=float),
        evaluation_seeds=(41, 42, 43, 44, 45),
    )
    rejected_harmful = validate_candidate_with_simulator(
        harmful_pred,
        sim_base,
        target_rate=0.05,
        n_simulations=5,
        n_steps=200,
        seed=41,
        sim_proposed=harmful_sim,
    )
    assert rejected_harmful.meets_target is False
    assert rejected_harmful.validation_status == "rejected_harmful_intervention"
    assert rejected_harmful.rejection_reason is not None

    zero_effect_sim = InterventionEstimate(
        intervention={"cleaning_frequency": 0.9},
        outcome_rate=0.10,
        samples=pd.Series([0.08, 0.10, 0.11, 0.09, 0.12]),
        confidence_interval=(0.08, 0.12),
        downstream_means=pd.Series(dtype=float),
        evaluation_seeds=(41, 42, 43, 44, 45),
    )
    rejected_zero = validate_candidate_with_simulator(
        beneficial_pred,
        sim_base,
        target_rate=0.20,
        n_simulations=5,
        n_steps=200,
        seed=41,
        sim_proposed=zero_effect_sim,
    )
    assert rejected_zero.meets_target is False
    assert rejected_zero.validation_status == "rejected_no_supported_reduction"

    good_sim = InterventionEstimate(
        intervention={"cleaning_frequency": 0.9},
        outcome_rate=0.01,
        samples=pd.Series([0.00, 0.01, 0.02, 0.01, 0.01]),
        confidence_interval=(0.00, 0.02),
        downstream_means=pd.Series(dtype=float),
        evaluation_seeds=(41, 42, 43, 44, 45),
    )
    accepted = validate_candidate_with_simulator(
        beneficial_pred,
        sim_base,
        target_rate=0.05,
        n_simulations=5,
        n_steps=200,
        seed=41,
        sim_proposed=good_sim,
    )
    assert accepted.meets_target is True
    assert accepted.validation_status == "validated_beneficial"


def test_abstention_on_insufficient_seeds_fallback_discovery_and_missing_outcome():
    twin, discovered, _ = _fit_pcmci_twin(seed=100, n_steps=700)

    low_n = find_minimum_effective(
        ["cleaning_frequency"],
        target_rate=0.05,
        n_simulations=1,
        n_steps=150,
        seed=41,
        twin=twin,
        discovery_result=discovered,
    )
    assert low_n.abstained is True
    assert low_n.recommendation is None
    assert low_n.validation_status == "abstained_insufficient_evaluation_data"

    fallback_disc = DiscoveryResult(
        edges=set(discovered.edges),
        undirected_edges=set(),
        lag_by_edge=dict(discovered.lag_by_edge),
        lags_by_edge=dict(discovered.lags_by_edge),
        stability=dict(discovered.stability),
        method="lagged-correlation fallback",
        note="synthetic fallback for safety test",
    )
    assert recommend(["cleaning_frequency"], n_simulations=4, n_steps=150, twin=twin, discovery_result=fallback_disc) == []
    fallback_res = find_minimum_effective(
        ["cleaning_frequency"],
        target_rate=0.05,
        n_simulations=4,
        n_steps=150,
        seed=41,
        twin=twin,
        discovery_result=fallback_disc,
    )
    assert fallback_res.abstained is True
    assert fallback_res.recommendation is None
    assert fallback_res.validation_status == "abstained_fallback_not_causal"

    broken_twin = CausalMechanismTwin(
        nodes=twin.nodes,
        topo_order=twin.topo_order,
        mechanisms={k: v for k, v in twin.mechanisms.items() if k != "explosion"},
        max_lag=twin.max_lag,
        initial_means=twin.initial_means,
        graph_edges=twin.graph_edges,
        effective_edges=twin.effective_edges,
        assumptions=twin.assumptions,
    )
    missing_outcome_res = find_minimum_effective(
        ["cleaning_frequency"],
        target_rate=0.05,
        n_simulations=4,
        n_steps=150,
        seed=41,
        twin=broken_twin,
        discovery_result=discovered,
    )
    assert missing_outcome_res.abstained is True
    assert missing_outcome_res.recommendation is None
    assert missing_outcome_res.validation_status == "abstained_missing_outcome_mechanism"


def test_recommender_works_with_multi_episode_and_single_episode_data():
    episodes = []
    for ep_id, seed in enumerate((101, 102, 103)):
        df = simulate_observational_data(seed=seed, n_steps=260).data
        df["simulation"] = ep_id
        episodes.append(df)
    multi_obs = pd.concat(episodes, ignore_index=True)
    multi_graph = discover_graph(multi_obs, episode_col="simulation", time_col="time", bootstrap_runs=0)

    multi_res = find_minimum_effective(
        ["cleaning_frequency"],
        target_rate=0.05,
        n_simulations=4,
        n_steps=200,
        seed=71,
        observational_data=multi_obs,
        discovery_result=multi_graph,
    )
    assert not multi_res.abstained
    assert multi_res.recommendation is not None
    assert multi_res.recommendation.meets_target is True
    assert multi_res.recommendation.validation_status == "validated_beneficial"
    assert multi_res.candidate_ordering == "learned_twin_rank"
    assert multi_res.selected_twin_rank == multi_res.recommendation.twin_rank
    assert multi_res.selection_rationale is not None


def test_simulator_outcomes_cannot_alter_learned_twin_ranking(monkeypatch):
    twin, discovered, _ = _fit_pcmci_twin(seed=100, n_steps=700)
    twin_only = recommend(
        ["cleaning_frequency"],
        target_rate=0.05,
        n_simulations=5,
        n_steps=180,
        seed=41,
        twin=twin,
        discovery_result=discovered,
        validate_with_simulator=False,
    )
    expected_order = [r.changes for r in twin_only]
    expected_ranks = [r.twin_rank for r in twin_only]
    assert expected_ranks == list(range(len(twin_only)))

    import engine.recommender as rec_mod

    # Inject adversarial simulator outcomes where twin rank 0 is rejected (harmful) and rank 1 passes.
    def _mock_estimate(intervention, *, n_simulations=20, n_steps=400, seed=19, warmup=50, config=None):
        seeds = tuple(int(seed) + i for i in range(n_simulations))
        if not intervention:
            vals = [0.12] * n_simulations
        elif intervention == expected_order[0]:
            vals = [0.40 + 0.01 * i for i in range(n_simulations)]  # rank 0 made harmful by simulator
        else:
            vals = [0.01 for _ in range(n_simulations)]
        s = pd.Series(vals)
        return InterventionEstimate(
            dict(intervention),
            float(s.mean()),
            s,
            (float(s.min()), float(s.max())),
            pd.Series(dtype=float),
            evaluation_seeds=seeds,
        )

    monkeypatch.setattr(rec_mod, "estimate_effect", _mock_estimate)
    validated = recommend(
        ["cleaning_frequency"],
        target_rate=0.05,
        n_simulations=4,
        n_steps=180,
        seed=41,
        twin=twin,
        discovery_result=discovered,
        validate_with_simulator=True,
    )
    assert [r.changes for r in validated] == expected_order
    assert [r.twin_rank for r in validated] == expected_ranks
    assert validated[0].validation_status == "rejected_harmful_intervention"
    assert validated[0].meets_target is False
    assert validated[1].validation_status == "validated_beneficial"
    assert validated[1].meets_target is True

    selected_res = find_minimum_effective(
        ["cleaning_frequency"],
        target_rate=0.05,
        n_simulations=4,
        n_steps=180,
        seed=41,
        twin=twin,
        discovery_result=discovered,
    )
    assert selected_res.candidate_ordering == "learned_twin_rank"
    assert selected_res.recommendation is not None
    assert selected_res.recommendation.twin_rank != 0
    assert selected_res.selected_twin_rank == selected_res.recommendation.twin_rank
    assert "twin_rank=" in (selected_res.selection_rationale or "")


def test_outcome_orientation_audit_tracks_provenance_conflicts_and_cycles():
    discovered = DiscoveryResult(
        edges={("cleaning_frequency", "dust_accumulation"), ("ignition_risk", "explosion")},
        undirected_edges={("dust_accumulation", "explosion")},
        lag_by_edge={("cleaning_frequency", "dust_accumulation"): 1, ("ignition_risk", "explosion"): 0},
        lags_by_edge={("cleaning_frequency", "dust_accumulation"): (1,), ("ignition_risk", "explosion"): (0,)},
        stability={},
        method="PCMCI+ (ParCorr, fdr_bh)",
        note="test",
    )
    edges, lags, audit = apply_terminal_outcome_constraint(discovered, outcome="explosion")
    assert set(audit.discovered_edges) == discovered.edges
    assert audit.domain_oriented_edges == (("dust_accumulation", "explosion"),)
    assert audit.edge_provenance[("cleaning_frequency", "dust_accumulation")] == "pcmci_discovered"
    assert audit.edge_provenance[("dust_accumulation", "explosion")] == "domain_constraint_terminal_outcome"
    assert ("dust_accumulation", "explosion") in edges
    assert lags[("dust_accumulation", "explosion")] == (0,)
    assert audit.conflicts == ()

    # Reverse edge conflict: (explosion -> dust_accumulation) already discovered.
    conflict_disc = DiscoveryResult(
        edges={("explosion", "dust_accumulation")},
        undirected_edges={("dust_accumulation", "explosion")},
        lag_by_edge={("explosion", "dust_accumulation"): 0},
        lags_by_edge={("explosion", "dust_accumulation"): (0,)},
        stability={},
        method="PCMCI+ (ParCorr, fdr_bh)",
        note="conflict test",
    )
    c_edges, _, c_audit = apply_terminal_outcome_constraint(conflict_disc, outcome="explosion")
    assert ("dust_accumulation", "explosion") not in c_edges
    assert len(c_audit.conflicts) == 1
    assert "Conflicting direction" in c_audit.conflicts[0]
    with pytest.raises(ValueError, match="Conflicting direction"):
        apply_terminal_outcome_constraint(conflict_disc, outcome="explosion", strict=True)

    # Cycle detection: explosion -> ignition_risk -> dust_accumulation at lag 0 + undirected (dust_accumulation, explosion).
    cycle_disc = DiscoveryResult(
        edges={("explosion", "ignition_risk"), ("ignition_risk", "dust_accumulation")},
        undirected_edges={("dust_accumulation", "explosion")},
        lag_by_edge={("explosion", "ignition_risk"): 0, ("ignition_risk", "dust_accumulation"): 0},
        lags_by_edge={("explosion", "ignition_risk"): (0,), ("ignition_risk", "dust_accumulation"): (0,)},
        stability={},
        method="PCMCI+ (ParCorr, fdr_bh)",
        note="cycle test",
    )
    cyc_edges, _, cyc_audit = apply_terminal_outcome_constraint(cycle_disc, outcome="explosion")
    assert ("dust_accumulation", "explosion") not in cyc_edges
    assert len(cyc_audit.cycle_rejections) == 1
    assert "Cycle rejected" in cyc_audit.cycle_rejections[0]
    with pytest.raises(ValueError, match="Cycle rejected"):
        apply_terminal_outcome_constraint(cycle_disc, outcome="explosion", strict=True)


def test_calibration_diagnostics_separate_directional_benefit_from_accuracy():
    from engine.recommender import TwinCandidatePrediction

    twin, _, _ = _fit_pcmci_twin(seed=100, n_steps=700)
    cal = evaluate_twin_calibration(
        twin,
        held_out_interventions=[{"cleaning_frequency": 0.90}, {"feed_rate": 0.40}],
        n_simulations=6,
        n_steps=200,
        seed=2100,
        mae_threshold=0.05,
        reduction_mae_threshold=0.05,
    )
    assert cal.n_held_out == 2
    assert cal.mae_rate_error is not None
    assert cal.mae_reduction_error is not None
    assert cal.evaluation_seeds == (2100, 2101, 2102, 2103, 2104, 2105)
    assert len(cal.per_intervention) == 2

    # Construct a beneficial candidate with large quantitative prediction error (> 0.05 threshold).
    pred = TwinCandidatePrediction(
        changes={"cleaning_frequency": 0.90},
        relative_change=0.35,
        twin_baseline_rate=0.25,
        twin_predicted_rate=0.20,
        twin_trajectory_interval=(0.15, 0.25),
        twin_risk_reduction=0.05,
        twin_meets_target=False,
        twin_beneficial=True,
        twin_rank=0,
    )
    sim_base = InterventionEstimate(
        intervention={},
        outcome_rate=0.14,
        samples=pd.Series([0.12, 0.13, 0.15, 0.16]),
        confidence_interval=(0.12, 0.16),
        downstream_means=pd.Series(dtype=float),
        evaluation_seeds=(81, 82, 83, 84),
    )
    sim_prop = InterventionEstimate(
        intervention={"cleaning_frequency": 0.90},
        outcome_rate=0.01,
        samples=pd.Series([0.00, 0.01, 0.02, 0.01]),
        confidence_interval=(0.00, 0.02),
        downstream_means=pd.Series(dtype=float),
        evaluation_seeds=(81, 82, 83, 84),
    )
    rec = validate_candidate_with_simulator(
        pred,
        sim_base,
        target_rate=0.05,
        n_simulations=4,
        n_steps=200,
        seed=81,
        sim_proposed=sim_prop,
        calibration_mae_threshold=0.05,
        calibration_reduction_mae_threshold=0.05,
    )
    assert rec.meets_target is True
    assert rec.validation_status == "validated_beneficial"
    assert rec.prediction_error == pytest.approx(0.19)
    assert rec.calibration_status == "calibration_insufficient"
    summary = summarize_twin_calibration([rec, rec], mae_threshold=0.05, reduction_mae_threshold=0.05)
    assert summary.calibration_passed is False
    assert summary.calibration_status == "calibration_insufficient"


def test_dashboard_handles_unavailable_uncertainty_and_derives_seed_metadata(monkeypatch):
    import visualization.dashboard as dash_mod
    from tests.test_extensions import _DummyStreamlit

    recorded_kwargs = []
    orig_compare_paired = dash_mod.compare_paired_interventions

    def _spy_compare_paired(baseline, proposed, **kwargs):
        recorded_kwargs.append((len(baseline.samples), baseline.evaluation_seeds, kwargs))
        return orig_compare_paired(baseline, proposed, **kwargs)

    # Single-sample compare_to_baseline -> unavailable SE and CI must render without error.
    def _single_sample_compare(intervention, *, n_simulations=30, n_steps=500, seed=19, config=None):
        s_base = pd.Series([0.10])
        s_prop = pd.Series([0.02])
        b = InterventionEstimate({}, 0.10, s_base, (0.10, 0.10), pd.Series(dtype=float), evaluation_seeds=(seed,))
        p = InterventionEstimate(dict(intervention), 0.02, s_prop, (0.02, 0.02), pd.Series(dtype=float), evaluation_seeds=(seed,))
        return b, p

    monkeypatch.setattr(dash_mod, "compare_paired_interventions", _spy_compare_paired)
    monkeypatch.setattr(dash_mod, "compare_to_baseline", _single_sample_compare)
    dummy = _DummyStreamlit(scenario_index=0)
    dash_mod.render_dashboard(dummy)
    assert recorded_kwargs
    n_samples, seeds_seen, kwargs = recorded_kwargs[0]
    assert n_samples == 1
    assert seeds_seen == (7,)
    assert "evaluation_seeds" not in kwargs  # never hardcoded in dashboard caller
