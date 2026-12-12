"""The experiments, each written so its answer could have come out the other way.

Five questions are asked, in this order:

1. Can a network this small count fish better than a rule can?
2. Can it tell nineteen species apart, and does it still manage the rare ones?
3. What do the sea's conditions cost it, and does training through them help?
4. What do the reductions that make it fit on a vessel cost it -- in accuracy,
   and separately in robustness, which is the part nobody measures?
5. What does the resulting system save on the thing the company actually pays
   for, which is airtime?
"""

from __future__ import annotations

import copy

import numpy as np

from . import bandwidth, counting, edge, frames as frames_module, robustness, species, train
from .nets import SpeciesNet, parameters_of, to_tensor

SEEDS = (0, 1, 2)

#: Variants compared in the edge experiment. ``half resolution`` keeps the same
#: weights and halves the input, so it is the only one that needs no retraining.
VARIANTS = ("trained model", "int8", "pruned", "distilled", "half resolution")

#: Share of channels kept when pruning.
KEEP = 0.6
#: Width of the student in distillation, against a teacher of 20.
STUDENT_WIDTH = 11
#: Epochs of fine-tuning after pruning, and of distillation.
FINE_TUNE_EPOCHS = 8


# ---------------------------------------------------------------------------
# 1. Counting
# ---------------------------------------------------------------------------


def counting_run(seed: int, *, epochs: int, width: int = 20) -> dict:
    """Fit and score every counter on one seed's split."""
    split = frames_module.grouped_split("water", seed=seed)
    train_frames, validation_frames, test_frames = (
        split["train"], split["validation"], split["test"]
    )
    train_images = counting.images_for("water", train_frames)
    test_images = counting.images_for("water", test_frames)

    rows = []
    mean = counting.MeanCount().fit(train_images, train_frames)
    rows.append(
        {"method": "the training mean", "seed": seed,
         **counting.score(*mean.predict(test_images), test_frames).__dict__}
    )
    blob = counting.BlobCount().fit(train_images, train_frames)
    rows.append(
        {"method": "difference of Gaussians", "seed": seed,
         **counting.score(*blob.predict(test_images), test_frames).__dict__}
    )

    schedule = train.Schedule(epochs=epochs, batch=8, learning_rate=2e-3, seed=seed)
    model, history = train.train_catch(
        train_frames, validation_frames, width=width, schedule=schedule
    )
    floor = getattr(model, "peak_floor", counting.PEAK_FLOOR)
    scored = counting.score(
        *train.predict_catch(model, test_images), test_frames, floor=floor
    )
    rows.append({"method": "the network", "seed": seed, "fitted_peak_floor": floor,
                 **scored.__dict__})

    # The ceiling the representation allows: feed the true answer back through
    # the same peak finder and scoring code. Anything the network scores has to
    # be read against this, not against one.
    truth_heatmaps = np.stack([counting.occupancy(f) for f in test_frames])
    truth_counts = np.array([len(counting.centres(f)) for f in test_frames], dtype=float)
    rows.append(
        {"method": "the labels themselves", "seed": seed,
         **counting.score(
             truth_heatmaps, truth_counts, test_frames, floor=floor
         ).__dict__}
    )
    return {"rows": rows, "model": model, "history": history, "split": split}


def counting_cross_domain(model, limit: int = 400) -> dict:
    """What the water-trained counter says about frames from the other domain.

    A fish on a sorting table is still a fish, so a counter that had learned
    what a fish is would report about one. This is the cheapest available test
    of whether it learned that, or learned what this particular aquarium looks
    like.
    """
    deck_frames = frames_module.frames("deck")[:limit]
    images = np.asarray(
        [np.asarray(image) for image in _resized(deck_frames, counting.SIDE)]
    )
    _, counts = train.predict_catch(model, images)
    truth = np.array([f.fish_count() for f in deck_frames], dtype=float)
    return {
        "images": int(len(deck_frames)),
        "true_mean_count": round(float(truth.mean()), 3),
        "predicted_mean_count": round(float(counts.mean()), 3),
        "mean_absolute_error": round(float(np.abs(counts - truth).mean()), 3),
    }


def _resized(frame_list, side):
    from PIL import Image

    out = []
    for frame in frame_list:
        out.append(frames_module.load_image(frame).resize((side, side), Image.BILINEAR))
    frames_module.release()
    return out


# ---------------------------------------------------------------------------
# 2. Species
# ---------------------------------------------------------------------------


def species_run(seed: int, *, epochs: int, width: int = 20) -> dict:
    """Fit and score every classifier on one seed's split."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    split = frames_module.grouped_split("deck", seed=seed)
    data = species.dataset(split)
    (x_train, y_train) = data["train"]
    (x_validation, y_validation) = data["validation"]
    (x_test, y_test) = data["test"]

    rows = []
    majority = species.MajorityClass().fit(x_train, y_train)
    rows.append({"method": "the commonest species", "seed": seed,
                 **species.score(y_test, majority.predict(x_test))})

    # The hand-built features are fitted on a subsample: the point of the
    # comparison is whether a learned representation is needed at all, and
    # thirty-five statistics over twelve thousand images take longer to compute
    # than the network takes to train.
    subsample = np.random.default_rng(seed).permutation(len(x_train))[:4000]
    scaler = StandardScaler().fit(species.hand_features(x_train[np.sort(subsample)]))
    classical = LogisticRegression(max_iter=2000).fit(
        scaler.transform(species.hand_features(x_train[np.sort(subsample)])),
        y_train[np.sort(subsample)],
    )
    predicted = classical.predict(scaler.transform(species.hand_features(x_test)))
    rows.append({"method": "colour and gradient statistics", "seed": seed,
                 **species.score(y_test, predicted)})

    schedule = train.Schedule(epochs=epochs, batch=48, learning_rate=3e-3, seed=seed)
    model, history = train.train_species(
        x_train, y_train, x_validation, y_validation,
        classes=species.CLASSES, width=width, schedule=schedule,
    )
    rows.append({"method": "the network", "seed": seed,
                 **species.score(y_test, train.predict_species(model, x_test))})
    return {"rows": rows, "model": model, "history": history, "data": data}


# ---------------------------------------------------------------------------
# 3. Robustness
# ---------------------------------------------------------------------------


def counting_under_weather(model, test_frames, *, seed: int = 0) -> list[dict]:
    """Score the counter on clean frames and on each degraded version of them."""
    clean = counting.images_for("water", test_frames)
    floor = getattr(model, "peak_floor", counting.PEAK_FLOOR)
    rows = [{"condition": "clean", "strength": 0,
             **counting.score(
                 *train.predict_catch(model, clean), test_frames, floor=floor
             ).__dict__}]
    for degradation in robustness.DEGRADATIONS:
        spoiled = robustness.apply(clean, degradation, seed=seed)
        scored = counting.score(
            *train.predict_catch(model, spoiled), test_frames, floor=floor
        )
        rows.append({"condition": degradation.name, "strength": degradation.strength,
                     "why": degradation.why, **scored.__dict__})
    return rows


def species_under_weather(model, x_test, y_test, *, seed: int = 0) -> list[dict]:
    """The same, for the species classifier."""
    rows = [{"condition": "clean", "strength": 0,
             **species.score(y_test, train.predict_species(model, x_test))}]
    for degradation in robustness.DEGRADATIONS:
        spoiled = robustness.apply(x_test, degradation, seed=seed)
        rows.append({"condition": degradation.name, "strength": degradation.strength,
                     "why": degradation.why,
                     **species.score(y_test, train.predict_species(model, spoiled))})
    return rows


def weather_trained(split, *, epochs: int, width: int = 20, seed: int = 0):
    """Train the counter through the weather, to see what it buys back."""
    schedule = train.Schedule(epochs=epochs, batch=8, learning_rate=2e-3, seed=seed)
    model, history = train.train_catch(
        split["train"], split["validation"], width=width, schedule=schedule,
        degradations=robustness.DEGRADATIONS,
    )
    return model, history


# ---------------------------------------------------------------------------
# 4. Edge variants
# ---------------------------------------------------------------------------


def _fine_tune_catch(model, split, *, epochs: int, seed: int):
    """A short run of the counter's own loss, to recover what pruning removed."""
    import torch
    from torch import nn

    train_frames = split["train"]
    images = counting.images_for("water", train_frames)
    targets = np.stack([counting.occupancy(f) for f in train_frames])
    counts = np.array([len(counting.centres(f)) for f in train_frames], dtype=np.float32)
    rng = np.random.default_rng(seed)
    optimiser = torch.optim.Adam(model.parameters(), lr=5e-4)
    positive = torch.tensor(train.POSITIVE_WEIGHT)
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(train_frames))
        for start in range(0, len(order) - 8 + 1, 8):
            rows = order[start : start + 8]
            x = to_tensor(np.ascontiguousarray(images[rows]))
            y = torch.from_numpy(np.ascontiguousarray(targets[rows]))
            n = torch.from_numpy(counts[rows])
            logits, predicted = model(x)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, y, pos_weight=positive
            ) + train.COUNT_WEIGHT * nn.functional.l1_loss(predicted, n)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    model.eval()
    return model


def _distil_species(teacher, data, *, epochs: int, seed: int, width: int):
    """Train a narrower classifier against the teacher's answers, not the labels."""
    import torch
    from torch import nn

    x_train = data["train"][0]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    student = SpeciesNet(species.CLASSES, width=width)
    optimiser = torch.optim.Adam(student.parameters(), lr=3e-3)
    teacher.eval()
    for _ in range(epochs):
        order = rng.permutation(len(x_train))
        for start in range(0, len(order) - 48 + 1, 48):
            rows = np.sort(order[start : start + 48])
            x = to_tensor(x_train[rows])
            with torch.no_grad():
                target = torch.softmax(teacher(x) / 3.0, dim=1)
            loss = nn.functional.kl_div(
                torch.log_softmax(student(x) / 3.0, dim=1), target, reduction="batchmean"
            )
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    student.eval()
    return student


def species_variants(model, data, *, seed: int = 0) -> tuple[list[dict], dict]:
    """Every reduction applied to the species classifier, measured three ways."""
    import torch

    x_train, _ = data["train"]
    x_test, y_test = data["test"]
    torch.backends.quantized.engine = edge.engine()

    built: dict[str, object] = {"trained model": model}
    built["int8"] = edge.quantise(model, x_train, species.SIDE)
    pruned = edge.prune(model, KEEP)
    built["pruned"] = _fine_tune_species(pruned, data, epochs=FINE_TUNE_EPOCHS, seed=seed)
    built["distilled"] = _distil_species(
        model, data, epochs=FINE_TUNE_EPOCHS, seed=seed, width=STUDENT_WIDTH
    )
    built["half resolution"] = model

    rows = []
    for name, variant in built.items():
        half = name == "half resolution"
        side = species.SIDE // 2 if half else species.SIDE
        images = x_test[:, ::2, ::2] if half else x_test
        measurement = edge.measure(
            variant, name, side,
            note="the same weights, fed half-size frames" if half else "",
        )
        scored = species.score(y_test, train.predict_species(variant, images))
        rows.append({**measurement.__dict__, **scored, "task": "species"})
    return rows, built


def _fine_tune_species(model, data, *, epochs: int, seed: int):
    import torch
    from torch import nn

    x_train, y_train = data["train"]
    rng = np.random.default_rng(seed)
    optimiser = torch.optim.Adam(model.parameters(), lr=5e-4)
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(x_train))
        for start in range(0, len(order) - 48 + 1, 48):
            rows = np.sort(order[start : start + 48])
            x = to_tensor(x_train[rows])
            y = torch.from_numpy(y_train[rows]).long()
            loss = nn.functional.cross_entropy(model(x), y)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    model.eval()
    return model


def counting_variants(model, split, *, seed: int = 0) -> tuple[list[dict], dict]:
    """Every reduction applied to the counter."""
    import torch

    train_frames, test_frames = split["train"], split["test"]
    train_images = counting.images_for("water", train_frames)
    test_images = counting.images_for("water", test_frames)
    torch.backends.quantized.engine = edge.engine()

    built: dict[str, object] = {"trained model": model}
    built["int8"] = edge.quantise(model, train_images, counting.SIDE)
    pruned = edge.prune(copy.deepcopy(model), KEEP)
    built["pruned"] = _fine_tune_catch(pruned, split, epochs=FINE_TUNE_EPOCHS, seed=seed)
    built["half resolution"] = model

    rows = []
    for name, variant in built.items():
        half = name == "half resolution"
        side = counting.SIDE // 2 if half else counting.SIDE
        images = test_images[:, ::2, ::2] if half else test_images
        measurement = edge.measure(
            variant, name, side,
            note="the same weights, fed half-size frames" if half else "",
        )
        heatmaps, counts = train.predict_catch(variant, images)
        # Every variant is scored at the threshold the full model fitted, so
        # the comparison is of models rather than of thresholds.
        scored = counting.score(
            heatmaps, counts, test_frames, side=side,
            floor=getattr(model, "peak_floor", counting.PEAK_FLOOR),
        )
        rows.append({**measurement.__dict__, **scored.__dict__, "task": "counting"})
    return rows, built


#: Frames used for the fragility sweep. Five variants across ten conditions is
#: fifty passes over the test set, so it is run on a fixed subsample; the
#: subsample is the first N of an already shuffled split, not a chosen one.
FRAGILITY_IMAGES = 800


def variants_under_weather(
    built: dict, x_test, y_test, *, seed: int = 0, limit: int = FRAGILITY_IMAGES
) -> list[dict]:
    """Does making a model smaller also make it more fragile?

    The question the trade-off tables usually leave out. A variant that loses
    one point of accuracy on clean frames and ten on wet ones has not saved the
    company anything.
    """
    x_test, y_test = x_test[:limit], y_test[:limit]
    spoiled_by_condition = {
        robustness.label(d): robustness.apply(x_test, d, seed=seed)
        for d in robustness.DEGRADATIONS
    }
    rows = []
    for name, variant in built.items():
        half = name == "half resolution"
        clean = x_test[:, ::2, ::2] if half else x_test
        base = species.score(y_test, train.predict_species(variant, clean))
        for degradation in robustness.DEGRADATIONS:
            spoiled = spoiled_by_condition[robustness.label(degradation)]
            if half:
                spoiled = spoiled[:, ::2, ::2]
            scored = species.score(y_test, train.predict_species(variant, spoiled))
            rows.append(
                {
                    "variant": name,
                    "condition": robustness.label(degradation),
                    "images": int(len(y_test)),
                    "clean_balanced_accuracy": base["balanced_accuracy"],
                    "degraded_balanced_accuracy": scored["balanced_accuracy"],
                    "lost": round(
                        base["balanced_accuracy"] - scored["balanced_accuracy"], 4
                    ),
                    # Absolute loss is not comparable across variants: a model
                    # that only scores 0.39 on clean frames cannot lose more
                    # than 0.39, so measuring fragility by how much is lost
                    # rewards a model for being bad to begin with. The share
                    # still standing is the comparable figure.
                    "retained": round(
                        scored["balanced_accuracy"] / base["balanced_accuracy"], 4
                    ) if base["balanced_accuracy"] > 0 else 0.0,
                }
            )
    return rows
