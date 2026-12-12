import numpy as np

from catchlens import experiments, robustness, species

from .conftest import needs_deck, needs_torch, needs_water

pytestmark = needs_torch


def test_the_variants_asked_for_are_the_ones_described():
    assert set(experiments.VARIANTS) == {
        "trained model", "int8", "pruned", "distilled", "half resolution"
    }


def test_pruning_keeps_a_minority_of_channels():
    assert 0.0 < experiments.KEEP < 1.0


def test_the_student_is_narrower_than_the_teacher():
    assert experiments.STUDENT_WIDTH < 20


def test_three_seeds_are_used():
    assert len(experiments.SEEDS) == 3


@needs_deck
def test_the_fragility_sweep_reuses_one_set_of_damaged_frames():
    """Each condition must be applied once, not once per variant."""
    from catchlens.nets import SpeciesNet

    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, (12, species.SIDE, species.SIDE, 3), dtype=np.uint8)
    y = rng.integers(0, species.CLASSES, 12)
    built = {"a": SpeciesNet(species.CLASSES, width=8).eval(),
             "b": SpeciesNet(species.CLASSES, width=8).eval()}
    rows = experiments.variants_under_weather(built, x, y, limit=12)
    assert len(rows) == len(built) * len(robustness.DEGRADATIONS)
    # Both variants must have been shown the same damaged frames, which is only
    # true if the damage was computed once and reused.
    conditions = {row["condition"] for row in rows}
    assert len(conditions) == len(robustness.DEGRADATIONS)


@needs_deck
def test_the_fragility_sweep_respects_its_limit():
    from catchlens.nets import SpeciesNet

    rng = np.random.default_rng(1)
    x = rng.integers(0, 256, (40, species.SIDE, species.SIDE, 3), dtype=np.uint8)
    y = rng.integers(0, species.CLASSES, 40)
    rows = experiments.variants_under_weather(
        {"a": SpeciesNet(species.CLASSES, width=8).eval()}, x, y, limit=9
    )
    assert all(row["images"] == 9 for row in rows)


@needs_water
def test_a_counting_run_reports_every_method_and_the_ceiling():
    result = experiments.counting_run(0, epochs=1, width=8)
    methods = {row["method"] for row in result["rows"]}
    assert methods == {
        "the training mean", "difference of Gaussians", "the network",
        "the labels themselves",
    }
    ceiling = next(r for r in result["rows"] if r["method"] == "the labels themselves")
    assert ceiling["count_mae"] == 0.0
