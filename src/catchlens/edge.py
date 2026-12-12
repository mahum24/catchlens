"""Making a trained model small enough and quick enough to run on the boat.

The company's constraint is not accuracy in the abstract. It is a camera and a
single-board computer on a vessel, running from the boat's own power, with the
only link back to shore a narrow and expensive one. So every model here is
measured three ways at once -- how well it scores, how long one frame takes,
and how much space it occupies -- and the point of the experiment is the
trade-off between them, not any one number.

Four reductions are compared against the trained model:

``int8``
    Post-training static quantisation. Weights and activations become eight-bit
    integers after a calibration pass over training images.
``pruned``
    Structured channel pruning. Channels are ranked by the magnitude of their
    batch-norm scale, the weakest are physically removed rather than zeroed, and
    the narrower model is fine-tuned briefly.
``distilled``
    A narrower network trained from scratch against the full model's outputs
    rather than against the labels.
``half resolution``
    The same model, fed frames at half the side length.

Latency is reported from a single thread. A vessel's computer is not running
one model on eight idle cores, and a measurement taken on eight idle cores
would flatter every model equally while telling the company nothing.
"""

from __future__ import annotations

import copy
import os
import tempfile
import time
from dataclasses import asdict, dataclass

import numpy as np

try:
    import torch
    from torch import nn
    from torch.ao.quantization import get_default_qconfig_mapping, quantize_fx
except Exception:  # pragma: no cover
    torch = None  # type: ignore

#: Frames timed per measurement, after a warm-up. The median is reported, not
#: the mean, because an operating system occasionally steals a whole frame.
TIMING_REPEATS = 21
WARMUP = 5

#: Images used to calibrate the quantiser's activation ranges.
CALIBRATION_IMAGES = 64


def engine() -> str:
    """The quantisation backend that suits this processor.

    PyTorch lists every backend it was built with, in an order that has nothing
    to do with the machine it is running on; picking the first one gave an x86
    laptop the ARM kernels and a latency figure that was twice what it should
    have been. The backend is therefore chosen from the architecture.
    """
    import platform

    supported = list(torch.backends.quantized.supported_engines)
    machine = platform.machine().lower()
    if machine in {"arm64", "aarch64"}:
        order = ["qnnpack", "x86", "fbgemm"]
    else:
        order = ["x86", "fbgemm", "qnnpack"]
    for candidate in order:
        if candidate in supported:
            return candidate
    raise RuntimeError(f"no usable quantisation backend in {supported}")


@dataclass(frozen=True)
class Measurement:
    """One model variant, measured three ways."""

    variant: str
    parameters: int
    megabytes: float
    milliseconds_per_frame: float
    threads: int
    backend: str
    note: str


def size_on_disk(model) -> float:
    """How many megabytes the model occupies when saved."""
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as handle:
        path = handle.name
    try:
        try:
            torch.jit.save(torch.jit.script(model), path)
        except Exception:
            torch.save(model.state_dict(), path)
        return round(os.path.getsize(path) / 1e6, 4)
    finally:
        os.unlink(path)


def latency(model, side: int, *, threads: int = 1) -> float:
    """Median milliseconds to put one frame through the model."""
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        frame = torch.rand(1, 3, side, side)
        with torch.no_grad():
            for _ in range(WARMUP):
                model(frame)
            taken = []
            for _ in range(TIMING_REPEATS):
                start = time.perf_counter()
                model(frame)
                taken.append(time.perf_counter() - start)
        return round(float(np.median(taken)) * 1000.0, 3)
    finally:
        torch.set_num_threads(previous)


def quantise(model, example_images: np.ndarray, side: int):
    """Post-training static quantisation, calibrated on real training frames.

    Calibration uses training images rather than random noise on purpose: the
    quantiser is choosing the numeric range each activation will be squeezed
    into, and noise has a different range from the sea.
    """
    from .nets import to_tensor

    torch.backends.quantized.engine = engine()
    mapping = get_default_qconfig_mapping(torch.backends.quantized.engine)
    example = torch.zeros(1, 3, side, side)
    prepared = quantize_fx.prepare_fx(copy.deepcopy(model).eval(), mapping, (example,))
    with torch.no_grad():
        for start in range(0, min(len(example_images), CALIBRATION_IMAGES), 8):
            prepared(to_tensor(example_images[start : start + 8]))
    return quantize_fx.convert_fx(prepared)


def _convolutions(model) -> list[tuple[nn.Conv2d, nn.BatchNorm2d | None]]:
    """Every convolution in order, paired with the batch-norm that follows it."""
    modules = [m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.BatchNorm2d))]
    pairs: list[tuple[nn.Conv2d, nn.BatchNorm2d | None]] = []
    index = 0
    while index < len(modules):
        current = modules[index]
        if isinstance(current, nn.Conv2d):
            following = modules[index + 1] if index + 1 < len(modules) else None
            if isinstance(following, nn.BatchNorm2d):
                pairs.append((current, following))
                index += 2
                continue
            pairs.append((current, None))
        index += 1
    return pairs


def _heads(model, chain: list[nn.Conv2d]) -> list[nn.Module]:
    """Every layer that reads the trunk's output rather than another layer's.

    Found by elimination: anything with weights that is not part of the
    convolution chain is a head. The counter has two of them -- a convolution
    producing the heatmap and a linear layer producing the count -- and an
    earlier version of this function trimmed only the last one it found, so a
    pruned counter raised a shape error the moment it was run. The test that
    runs a pruned two-headed model is what caught it.
    """
    chain_ids = {id(layer) for layer in chain}
    return [
        module
        for module in model.modules()
        if isinstance(module, (nn.Conv2d, nn.Linear)) and id(module) not in chain_ids
    ]


def prune(model, keep: float = 0.6):
    """Physically remove the weakest channels, by batch-norm scale.

    Zeroing a channel changes nothing about how long the model takes; the
    arithmetic still happens. The channels are therefore cut out of the weight
    tensors and the next layer's inputs are cut to match, so the pruned model is
    genuinely narrower rather than sparsely full.

    Only convolutions followed by a batch norm are pruned: that norm's scale is
    what says which channels carry anything. Whatever reads the last of them --
    one head or several -- has its inputs trimmed to match.
    """
    pruned = copy.deepcopy(model).eval()
    chain = [(conv, norm) for conv, norm in _convolutions(pruned) if norm is not None]
    previous_keep: np.ndarray | None = None
    for conv, norm in chain:
        if previous_keep is not None:
            conv.weight = nn.Parameter(conv.weight.data[:, previous_keep].clone())
            conv.in_channels = int(len(previous_keep))
        scale = norm.weight.data.abs().numpy()
        wanted = max(2, int(round(keep * len(scale))))
        chosen = np.sort(np.argsort(scale)[::-1][:wanted])
        conv.weight = nn.Parameter(conv.weight.data[chosen].clone())
        if conv.bias is not None:
            conv.bias = nn.Parameter(conv.bias.data[chosen].clone())
        conv.out_channels = int(len(chosen))
        for attribute in ("weight", "bias", "running_mean", "running_var"):
            value = getattr(norm, attribute)
            if value is None:
                continue
            trimmed = value.data[chosen].clone()
            if attribute in {"weight", "bias"}:
                setattr(norm, attribute, nn.Parameter(trimmed))
            else:
                setattr(norm, attribute, trimmed)
        norm.num_features = int(len(chosen))
        previous_keep = chosen

    if previous_keep is not None:
        for head in _heads(pruned, [conv for conv, _ in chain]):
            head.weight = nn.Parameter(head.weight.data[:, previous_keep].clone())
            if isinstance(head, nn.Conv2d):
                head.in_channels = int(len(previous_keep))
            else:
                head.in_features = int(len(previous_keep))
    return pruned


def measure(model, variant: str, side: int, *, note: str = "", threads: int = 1) -> Measurement:
    """Measure one variant three ways."""
    from .nets import parameters_of

    try:
        count = parameters_of(model)
    except Exception:
        count = 0
    return Measurement(
        variant=variant,
        parameters=count,
        megabytes=size_on_disk(model),
        milliseconds_per_frame=latency(model, side, threads=threads),
        threads=threads,
        backend=torch.backends.quantized.engine,
        note=note,
    )


def as_rows(measurements: list[Measurement]) -> list[dict]:
    """Measurements as plain dictionaries, for writing out."""
    return [asdict(m) for m in measurements]
