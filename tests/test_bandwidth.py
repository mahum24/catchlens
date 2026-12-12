import numpy as np

from catchlens import bandwidth


def _frames(n: int = 8) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (n, 64, 64, 3), dtype=np.uint8)


def test_a_frame_is_measured_rather_than_assumed():
    measured = bandwidth.frame_bytes(_frames())
    assert measured["frames_measured"] == 8
    assert measured["median_bytes"] > 0
    assert measured["largest_bytes"] >= measured["median_bytes"]


def test_a_record_is_much_smaller_than_a_frame():
    assert bandwidth.record_bytes()["bytes"] < 1000


def test_analysing_on_the_vessel_always_sends_less():
    frame = bandwidth.frame_bytes(_frames())
    record = bandwidth.record_bytes()
    for rate in bandwidth.TRIGGER_SWEEP:
        options = bandwidth.architectures(frame, record, trigger_rate=rate)
        assert options[-1].megabytes_per_day < options[0].megabytes_per_day


def test_clips_never_send_more_than_streaming_everything():
    frame = bandwidth.frame_bytes(_frames())
    record = bandwidth.record_bytes()
    for rate in bandwidth.TRIGGER_SWEEP:
        stream, clips, _ = bandwidth.architectures(frame, record, trigger_rate=rate)
        assert clips.megabytes_per_day <= stream.megabytes_per_day + 1e-6


def test_cost_scales_with_the_price():
    frame = bandwidth.frame_bytes(_frames())
    options = bandwidth.architectures(frame, bandwidth.record_bytes(), trigger_rate=0.2)
    table = bandwidth.cost_table(options, prices=(0.1, 1.0))
    name = options[0].name
    assert np.isclose(table[1][name], table[0][name] * 10, rtol=1e-3)


def test_feasibility_says_when_a_model_cannot_keep_up():
    assert bandwidth.feasibility(50.0, fps=1.0)["keeps_up_on_one_core"]
    assert not bandwidth.feasibility(50.0, fps=40.0)["keeps_up_on_one_core"]


def test_the_occupancy_sweep_covers_the_whole_range():
    assert min(bandwidth.TRIGGER_SWEEP) <= 0.01
    assert max(bandwidth.TRIGGER_SWEEP) == 1.0
