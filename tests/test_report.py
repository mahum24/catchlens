import numpy as np

from catchlens import report


def _rows(network_mae, rule_mae, ceiling_f1=0.9, network_f1=0.45):
    return [
        {"method": "the training mean", "count_mae": rule_mae, "point_f1": 0.0, "count_bias": 0.0},
        {"method": "the network", "count_mae": network_mae, "point_f1": network_f1, "count_bias": -0.5},
        {"method": "the labels themselves", "count_mae": 0.0, "point_f1": ceiling_f1, "count_bias": 0.0},
    ]


def test_a_win_is_only_a_win_when_the_error_is_lower():
    better = report._summarise_counting(_rows(4.0, 7.0))
    worse = report._summarise_counting(_rows(8.0, 7.0))
    assert better["network_beats_every_rule_on_count"]
    assert not worse["network_beats_every_rule_on_count"]


def test_the_ceiling_is_the_labels_not_one():
    summary = report._summarise_counting(_rows(4.0, 7.0, ceiling_f1=0.9, network_f1=0.45))
    assert summary["point_f1_ceiling"] == 0.9
    assert np.isclose(summary["share_of_ceiling_reached"], 0.5)


def test_the_ceiling_row_is_not_counted_as_a_rival():
    summary = report._summarise_counting(_rows(4.0, 7.0))
    assert summary["count_error_improvement"] == 3.0


def test_balanced_accuracy_decides_the_species_winner():
    rows = [
        {"method": "the commonest species", "accuracy": 0.9, "balanced_accuracy": 0.05,
         "worst_class_recall": 0.0},
        {"method": "the network", "accuracy": 0.8, "balanced_accuracy": 0.78,
         "worst_class_recall": 0.4},
    ]
    summary = report._summarise_species(rows)
    assert summary["network_beats_every_rule"]
    assert np.isclose(summary["balanced_accuracy_improvement"], 0.73)


def _edge_section(int8_ms, base_ms=10.0):
    rows = [
        {"variant": "trained model", "megabytes": 1.0, "milliseconds_per_frame": base_ms,
         "balanced_accuracy": 0.8, "count_mae": 4.0},
        {"variant": "int8", "megabytes": 0.3, "milliseconds_per_frame": int8_ms,
         "balanced_accuracy": 0.79, "count_mae": 4.1},
    ]
    return {
        "counting": rows,
        "species": rows,
        "fragility": [
            {"variant": "trained model", "lost": 0.05, "retained": 0.95,
             "clean_balanced_accuracy": 0.8},
            {"variant": "trained model", "lost": 0.15, "retained": 0.85,
             "clean_balanced_accuracy": 0.8},
            {"variant": "int8", "lost": 0.20, "retained": 0.70,
             "clean_balanced_accuracy": 0.79},
            {"variant": "int8", "lost": 0.30, "retained": 0.60,
             "clean_balanced_accuracy": 0.79},
        ],
    }


def test_quantisation_is_only_called_faster_when_it_is():
    slower = report._summarise_edge(_edge_section(int8_ms=20.0))
    faster = report._summarise_edge(_edge_section(int8_ms=5.0))
    assert slower["species"]["quantisation_is_faster"] is False
    assert faster["species"]["quantisation_is_faster"] is True


def test_the_smallest_and_the_fastest_are_found_separately():
    summary = report._summarise_edge(_edge_section(int8_ms=20.0))
    assert summary["species"]["smallest"] == "int8"
    assert summary["species"]["fastest"] == "trained model"


def test_fragility_reports_the_mean_and_the_worst():
    summary = report._summarise_edge(_edge_section(int8_ms=20.0))
    assert np.isclose(summary["fragility"]["int8"]["mean_balanced_accuracy_lost"], 0.25)
    assert np.isclose(summary["fragility"]["int8"]["worst_condition_lost"], 0.30)


def test_a_reduction_that_costs_robustness_is_flagged():
    summary = report._summarise_edge(_edge_section(int8_ms=20.0))
    assert summary["fragility_verdict"]["reduction_increases_fragility"]
    assert "int8" in summary["fragility_verdict"]["variants_measurably_more_fragile"]


def test_fragility_is_ranked_by_what_is_left_not_by_what_is_lost():
    """A weak model loses less in absolute terms; that must not read as robust."""
    section = {
        "counting": [], "species": [],
        "fragility": [
            {"variant": "trained model", "lost": 0.40, "retained": 0.50,
             "clean_balanced_accuracy": 0.80},
            {"variant": "half resolution", "lost": 0.10, "retained": 0.50,
             "clean_balanced_accuracy": 0.20},
        ],
    }
    summary = report._summarise_edge(section)
    # Equal share retained, very different absolute loss: neither is flagged.
    assert summary["fragility_verdict"]["variants_measurably_more_fragile"] == {}


def test_a_difference_inside_the_margin_is_not_reported_as_one():
    section = {
        "counting": [], "species": [],
        "fragility": [
            {"variant": "trained model", "lost": 0.3522, "retained": 0.5500,
             "clean_balanced_accuracy": 0.78},
            {"variant": "int8", "lost": 0.3526, "retained": 0.5496,
             "clean_balanced_accuracy": 0.78},
        ],
    }
    summary = report._summarise_edge(section)
    assert not summary["fragility_verdict"]["reduction_increases_fragility"]


def test_the_most_accurate_is_read_in_the_right_direction():
    summary = report._summarise_edge(_edge_section(int8_ms=20.0))
    # lower count error is better; higher balanced accuracy is better
    assert summary["counting"]["most_accurate"] == "trained model"
    assert summary["species"]["most_accurate"] == "trained model"
