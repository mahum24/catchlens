import numpy as np
import pytest

from catchlens import edge, species

from .conftest import needs_torch

pytestmark = needs_torch


def _catch():
    from catchlens.nets import CatchNet

    return CatchNet(width=12).eval()


def _species():
    from catchlens.nets import SpeciesNet

    return SpeciesNet(species.CLASSES, width=10).eval()


def test_the_backend_suits_this_processor():
    import platform
    import torch

    chosen = edge.engine()
    assert chosen in torch.backends.quantized.supported_engines
    if platform.machine().lower() not in {"arm64", "aarch64"}:
        assert chosen != "qnnpack", (
            "an x86 machine must not be given the ARM kernels; it was, and the "
            "quantised model looked twice as slow as it is"
        )


def test_pruning_actually_removes_weights():
    from catchlens.nets import parameters_of

    model = _species()
    pruned = edge.prune(model, keep=0.5)
    assert parameters_of(pruned) < parameters_of(model)


def test_a_pruned_model_still_runs_and_answers_the_right_shape():
    import torch

    pruned = edge.prune(_species(), keep=0.6)
    assert tuple(pruned(torch.zeros(2, 3, species.SIDE, species.SIDE)).shape) == (
        2, species.CLASSES
    )


def test_pruning_the_two_headed_model_keeps_both_heads():
    import torch

    pruned = edge.prune(_catch(), keep=0.6)
    logits, counts = pruned(torch.zeros(2, 3, 128, 128))
    assert logits.shape[0] == 2 and counts.shape == (2,)


def test_pruning_keeps_the_output_width():
    model = _species()
    pruned = edge.prune(model, keep=0.4)
    assert pruned.head.out_features == species.CLASSES


def test_quantising_shrinks_the_file():
    model = _species()
    images = np.random.default_rng(0).integers(
        0, 256, (16, species.SIDE, species.SIDE, 3), dtype=np.uint8
    )
    quantised = edge.quantise(model, images, species.SIDE)
    assert edge.size_on_disk(quantised) < edge.size_on_disk(model)


def test_a_quantised_model_still_answers_the_right_shape():
    import torch

    model = _species()
    images = np.random.default_rng(0).integers(
        0, 256, (16, species.SIDE, species.SIDE, 3), dtype=np.uint8
    )
    quantised = edge.quantise(model, images, species.SIDE)
    assert tuple(quantised(torch.zeros(1, 3, species.SIDE, species.SIDE)).shape) == (
        1, species.CLASSES
    )


def test_latency_is_a_positive_number_of_milliseconds():
    assert edge.latency(_species(), species.SIDE, threads=1) > 0


def test_a_measurement_records_the_conditions_it_was_taken_under():
    measurement = edge.measure(_species(), "trained model", species.SIDE)
    assert measurement.threads == 1
    assert measurement.backend
    assert measurement.megabytes > 0
