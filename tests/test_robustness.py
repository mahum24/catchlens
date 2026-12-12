import numpy as np

from catchlens import robustness


def _frame(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.linspace(40, 200, 64, dtype=np.float32)
    image = np.stack([np.outer(base, np.ones(64))] * 3, axis=2)
    image += rng.normal(0, 5, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def test_every_degradation_keeps_the_frame_the_same_shape_and_type():
    image = _frame()
    for degradation in robustness.DEGRADATIONS:
        out = robustness.apply(np.stack([image]), degradation)[0]
        assert out.shape == image.shape
        assert out.dtype == np.uint8


def test_every_degradation_actually_changes_the_frame():
    image = _frame()
    for degradation in robustness.DEGRADATIONS:
        out = robustness.apply(np.stack([image]), degradation)[0]
        assert not np.array_equal(out, image), robustness.label(degradation)


def test_low_light_darkens_and_the_stronger_setting_darkens_more():
    image = _frame()
    gentle, harsh = [d for d in robustness.DEGRADATIONS if d.name == "low light"]
    a = robustness.apply(np.stack([image]), gentle)[0].mean()
    b = robustness.apply(np.stack([image]), harsh)[0].mean()
    assert b < a < image.mean()


def test_green_water_takes_more_red_than_green():
    image = _frame()
    cast = [d for d in robustness.DEGRADATIONS if d.name == "green water"][-1]
    out = robustness.apply(np.stack([image]), cast)[0].astype(float)
    original = image.astype(float)
    assert (original[..., 0].mean() - out[..., 0].mean()) > (
        original[..., 1].mean() - out[..., 1].mean()
    )


def test_motion_blur_reduces_detail():
    image = _frame()
    blur = [d for d in robustness.DEGRADATIONS if d.name == "motion blur"][-1]
    out = robustness.apply(np.stack([image]), blur)[0].astype(float)
    assert np.abs(np.diff(out.mean(axis=2), axis=0)).mean() < np.abs(
        np.diff(image.astype(float).mean(axis=2), axis=0)
    ).mean()


def test_the_same_seed_gives_the_same_damage():
    image = _frame()
    for degradation in robustness.DEGRADATIONS:
        a = robustness.apply(np.stack([image]), degradation, seed=7)
        b = robustness.apply(np.stack([image]), degradation, seed=7)
        assert np.array_equal(a, b), robustness.label(degradation)


def test_each_condition_is_tried_at_two_strengths():
    names = [d.name for d in robustness.DEGRADATIONS]
    for name in set(names):
        assert names.count(name) == 2
