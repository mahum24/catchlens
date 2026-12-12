import numpy as np

from catchlens import cache, frames

from .conftest import needs_water


@needs_water
def test_the_cache_holds_one_row_per_frame():
    array = cache.load("water", 64)
    assert len(array) == len(frames.frames("water"))
    assert array.shape[1:] == (64, 64, 3)
    assert array.dtype == np.uint8


@needs_water
def test_the_index_points_at_the_right_row():
    positions = cache.index_of("water")
    all_frames = frames.frames("water")
    assert len(positions) == len(all_frames)
    for position, frame in enumerate(all_frames[:20]):
        assert positions[(frame.shard.name, frame.row)] == position


@needs_water
def test_two_sizes_do_not_share_a_file():
    assert cache.path_for("water", 64) != cache.path_for("water", 128)


@needs_water
def test_images_come_back_in_the_order_asked_for():
    from catchlens import counting

    split = frames.grouped_split("water", seed=0)
    chosen = split["test"][:5]
    forwards = counting.images_for("water", chosen, 64)
    backwards = counting.images_for("water", list(reversed(chosen)), 64)
    assert np.array_equal(forwards, backwards[::-1])
