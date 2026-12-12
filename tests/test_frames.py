import numpy as np
import pytest
from PIL import Image

from catchlens import frames

from .conftest import needs_deck, needs_water


def test_a_hash_is_sixty_four_bits():
    image = Image.fromarray(
        np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    )
    assert 0 <= frames.difference_hash(image) < 2**64


def test_an_image_hashes_the_same_after_recompression():
    pixels = np.random.default_rng(1).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    pixels = np.asarray(Image.fromarray(pixels).resize((128, 128)))
    original = Image.fromarray(pixels)
    import io

    buffer = io.BytesIO()
    original.save(buffer, format="JPEG", quality=85)
    buffer.seek(0)
    again = Image.open(buffer).convert("RGB")
    assert frames.hamming(frames.difference_hash(original), frames.difference_hash(again)) <= 6


def test_hamming_counts_differing_bits():
    assert frames.hamming(0b1011, 0b1000) == 2
    assert frames.hamming(7, 7) == 0


def test_byte_view_round_trips():
    values = [0, 1, 2**63, 2**64 - 1, 123456789]
    table = frames._as_bytes(values)
    rebuilt = [int(sum(int(b) << (8 * i) for i, b in enumerate(row))) for row in table]
    assert rebuilt == values


def test_grouping_merges_only_what_is_close(toy_frame):
    pairs = [(toy_frame, 0b0), (toy_frame, 0b1), (toy_frame, 0b1111111)]
    assert len(frames._group(pairs, 0)) == 3
    assert len(frames._group(pairs, 1)) == 2


def test_the_placeholder_category_is_never_kept(toy_frame):
    assert frames.PLACEHOLDER_CATEGORY not in set(toy_frame.categories.tolist())


def test_fish_count_excludes_blemishes(toy_frame):
    assert toy_frame.count == 4
    assert toy_frame.fish_count() == 3


@needs_water
def test_water_loads_with_the_shape_the_card_promises():
    summary = frames.summarise("water")
    assert summary["images"] == 1200
    assert set(summary["classes"]) == {"peix", "taca"}


@needs_deck
def test_deck_has_nineteen_species():
    assert len(frames.CLASS_NAMES["deck"]) == 19


@needs_water
def test_our_own_split_keeps_photographs_whole():
    split = frames.grouped_split("water", seed=0)
    seen = {name: {(f.shard.name, f.row) for f in part} for name, part in split.items()}
    assert not seen["train"] & seen["test"]
    assert not seen["train"] & seen["validation"]
    assert not seen["validation"] & seen["test"]


@needs_water
def test_a_split_that_does_not_add_to_one_is_refused():
    with pytest.raises(ValueError):
        frames.grouped_split("water", shares=(0.5, 0.3, 0.3))


@needs_water
def test_the_published_split_is_reported_honestly():
    report = frames.duplicate_report("water", bits=0)
    assert report["groups_crossing_a_split"] > 0, (
        "the finding this project reports is that the published split leaks; "
        "if that stops being true the prose has to change"
    )
