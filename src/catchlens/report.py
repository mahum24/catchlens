"""Running everything once and writing down what happened.

Every number the README and the charts show comes from the file this module
writes. Nothing is typed into the prose by hand, so the prose cannot drift away
from the result.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

from . import bandwidth, counting, edge, experiments, frames, nets, sources, species, train

REPORTS = Path(__file__).resolve().parents[2] / "reports"

#: Final settings. Chosen from short probe runs on the validation part of the
#: split, never from the test part.
COUNT_EPOCHS = 30
COUNT_WIDTH = 20
SPECIES_EPOCHS = 14
SPECIES_WIDTH = 20


def _processor() -> str:
    """A readable name for the processor the timings were taken on.

    ``platform.processor()`` answers "i386" on macOS whatever the chip is,
    which tells a reader nothing about a latency figure. The operating
    system's own description is used where it can be had.
    """
    import subprocess

    for command in (
        ["sysctl", "-n", "machdep.cpu.brand_string"],
        ["lscpu", "-p=MODELNAME"],
    ):
        try:
            out = subprocess.run(
                command, capture_output=True, text=True, timeout=5
            ).stdout.strip()
        except Exception:
            continue
        name = next(
            (line for line in out.splitlines() if line and not line.startswith("#")), ""
        )
        if name:
            return f"{name} ({platform.machine()})"
    return platform.processor() or platform.machine()


def run(*, seeds=experiments.SEEDS, quick: bool = False) -> dict:
    """Run every experiment and write ``reports/report.json``."""
    started = time.time()
    REPORTS.mkdir(parents=True, exist_ok=True)
    count_epochs = 3 if quick else COUNT_EPOCHS
    species_epochs = 2 if quick else SPECIES_EPOCHS
    used_seeds = seeds[:1] if quick else seeds

    report: dict = {
        "machine": {
            "platform": platform.platform(),
            "processor": _processor(),
            "quantisation_backend": edge.engine() if nets.available() else "n/a",
        },
        "sources": [
            {
                "name": s.name, "repo": s.repo, "licence": s.licence,
                "domain": s.domain, "note": s.note,
            }
            for s in sources.IMAGE_SOURCES
        ],
        "sources_rejected": [
            {"source": name, "why": why} for name, why in sources.REJECTED
        ],
        "settings": {
            "counting_epochs": count_epochs,
            "counting_width": COUNT_WIDTH,
            "species_epochs": species_epochs,
            "species_width": SPECIES_WIDTH,
            "seeds": list(used_seeds),
        },
    }

    # ---- what the data is -------------------------------------------------
    report["domains"] = {name: frames.summarise(name) for name in ("water", "deck")}
    report["leakage"] = {
        name: {
            "report": frames.duplicate_report(name),
            "sensitivity": frames.duplicate_sensitivity(name),
            "note": (
                "Grouping is single linkage, so a loose threshold chains "
                "slightly different photographs into one group; the strictest "
                "row, where two images must hash identically, is the one to "
                "read as a count. This project's own splits are cut at two "
                "bits and never use the published division."
            ),
        }
        for name in ("water", "deck")
    }

    # ---- 1 and 2: can it do the job at all --------------------------------
    counting_rows: list[dict] = []
    counter = None
    counting_split = None
    counting_history: list[dict] = []
    for seed in used_seeds:
        result = experiments.counting_run(seed, epochs=count_epochs, width=COUNT_WIDTH)
        counting_rows.extend(result["rows"])
        if counter is None:
            counter, counting_split = result["model"], result["split"]
            counting_history = result["history"]
    report["counting"] = {
        "rows": counting_rows,
        "summary": _summarise_counting(counting_rows),
        "history": counting_history,
        "parameters": nets.parameters_of(counter),
        "cross_domain": experiments.counting_cross_domain(counter),
    }

    species_rows: list[dict] = []
    classifier = None
    species_data = None
    species_history: list[dict] = []
    for seed in used_seeds:
        result = experiments.species_run(seed, epochs=species_epochs, width=SPECIES_WIDTH)
        species_rows.extend(result["rows"])
        if classifier is None:
            classifier, species_data = result["model"], result["data"]
            species_history = result["history"]
    report["species"] = {
        "rows": species_rows,
        "summary": _summarise_species(species_rows),
        "history": species_history,
        "parameters": nets.parameters_of(classifier),
    }

    # ---- 3: what the sea costs -------------------------------------------
    test_frames = counting_split["test"]
    x_test, y_test = species_data["test"]
    report["weather"] = {
        "counting": experiments.counting_under_weather(counter, test_frames),
        "species": experiments.species_under_weather(classifier, x_test, y_test),
    }
    hardened, hardened_history = experiments.weather_trained(
        counting_split, epochs=count_epochs, width=COUNT_WIDTH
    )
    report["weather"]["trained_through_it"] = {
        "rows": experiments.counting_under_weather(hardened, test_frames),
        "history": hardened_history,
    }

    # ---- 4: what the reductions cost -------------------------------------
    counting_variant_rows, _ = experiments.counting_variants(counter, counting_split)
    species_variant_rows, species_built = experiments.species_variants(
        classifier, species_data
    )
    report["edge"] = {
        "counting": counting_variant_rows,
        "species": species_variant_rows,
        "fragility": experiments.variants_under_weather(species_built, x_test, y_test),
    }
    report["edge"]["summary"] = _summarise_edge(report["edge"])

    # ---- 5: what it saves on airtime -------------------------------------
    clean = counting.images_for("water", test_frames)
    frame = bandwidth.frame_bytes(clean)
    record = bandwidth.record_bytes()
    options = bandwidth.architectures(frame, record, trigger_rate=0.2)
    fastest = min(
        row["milliseconds_per_frame"] for row in counting_variant_rows
    )
    report["bandwidth"] = {
        "frame": frame,
        "record": record,
        "architectures": bandwidth.as_rows(options),
        "sweep": bandwidth.sweep(frame, record),
        "cost": bandwidth.cost_table(options),
        "feasibility": {
            row["variant"]: bandwidth.feasibility(row["milliseconds_per_frame"])
            for row in counting_variant_rows
        },
        "fastest_milliseconds_per_frame": fastest,
    }

    report["seconds"] = round(time.time() - started, 1)
    (REPORTS / "report.json").write_text(json.dumps(report, indent=1, default=float))
    return report


def _summarise_counting(rows: list[dict]) -> dict:
    """Which counter won, by how much, and against what ceiling."""
    by_method: dict[str, list[dict]] = {}
    for row in rows:
        by_method.setdefault(row["method"], []).append(row)
    means = {
        method: {
            "count_mae": round(float(np.mean([r["count_mae"] for r in group])), 4),
            "point_f1": round(float(np.mean([r["point_f1"] for r in group])), 4),
            "count_bias": round(float(np.mean([r["count_bias"] for r in group])), 4),
        }
        for method, group in by_method.items()
    }
    network = means.get("the network", {})
    best_rule = min(
        (means[m]["count_mae"] for m in means if m not in {"the network", "the labels themselves"}),
        default=float("inf"),
    )
    ceiling = means.get("the labels themselves", {}).get("point_f1", 1.0)
    return {
        "means": means,
        "network_beats_every_rule_on_count": bool(network.get("count_mae", 1e9) < best_rule),
        "count_error_improvement": round(best_rule - network.get("count_mae", 0.0), 4),
        "point_f1_ceiling": ceiling,
        "share_of_ceiling_reached": round(
            network.get("point_f1", 0.0) / ceiling, 4
        ) if ceiling else 0.0,
    }


def _summarise_species(rows: list[dict]) -> dict:
    by_method: dict[str, list[dict]] = {}
    for row in rows:
        by_method.setdefault(row["method"], []).append(row)
    means = {
        method: {
            "accuracy": round(float(np.mean([r["accuracy"] for r in group])), 4),
            "balanced_accuracy": round(
                float(np.mean([r["balanced_accuracy"] for r in group])), 4
            ),
            "worst_class_recall": round(
                float(np.mean([r["worst_class_recall"] for r in group])), 4
            ),
        }
        for method, group in by_method.items()
    }
    network = means.get("the network", {})
    rivals = {m: v for m, v in means.items() if m != "the network"}
    best = max((v["balanced_accuracy"] for v in rivals.values()), default=0.0)
    return {
        "means": means,
        "network_beats_every_rule": bool(network.get("balanced_accuracy", 0) > best),
        "balanced_accuracy_improvement": round(
            network.get("balanced_accuracy", 0.0) - best, 4
        ),
    }


def _summarise_edge(edge_section: dict) -> dict:
    """The trade-off, stated as a sentence the company could act on."""
    out: dict = {}
    for task in ("counting", "species"):
        rows = edge_section.get(task) or []
        base = next((r for r in rows if r["variant"] == "trained model"), None)
        if base is None:
            continue
        metric = "count_mae" if task == "counting" else "balanced_accuracy"
        better_is_lower = task == "counting"
        entries = []
        for row in rows:
            entries.append(
                {
                    "variant": row["variant"],
                    "megabytes": row["megabytes"],
                    "milliseconds_per_frame": row["milliseconds_per_frame"],
                    metric: row[metric],
                    "size_against_trained": round(
                        row["megabytes"] / base["megabytes"], 3
                    ) if base["megabytes"] else 0.0,
                    "speed_against_trained": round(
                        base["milliseconds_per_frame"] / row["milliseconds_per_frame"], 3
                    ) if row["milliseconds_per_frame"] else 0.0,
                }
            )
        ranked = sorted(
            entries, key=lambda e: e[metric], reverse=not better_is_lower
        )
        out[task] = {
            "entries": entries,
            "smallest": min(entries, key=lambda e: e["megabytes"])["variant"],
            "fastest": min(entries, key=lambda e: e["milliseconds_per_frame"])["variant"],
            "most_accurate": ranked[0]["variant"],
            "quantisation_is_faster": bool(
                next(e["speed_against_trained"] for e in entries if e["variant"] == "int8") > 1.0
            ) if any(e["variant"] == "int8" for e in entries) else None,
        }
    fragility = edge_section["fragility"]
    by_variant: dict[str, dict[str, list[float]]] = {}
    clean: dict[str, float] = {}
    for row in fragility:
        entry = by_variant.setdefault(row["variant"], {"lost": [], "retained": []})
        entry["lost"].append(row["lost"])
        entry["retained"].append(row.get("retained", 0.0))
        clean[row["variant"]] = row.get("clean_balanced_accuracy", 0.0)
    out["fragility"] = {
        variant: {
            "clean_balanced_accuracy": clean.get(variant, 0.0),
            "mean_balanced_accuracy_lost": round(float(np.mean(values["lost"])), 4),
            "worst_condition_lost": round(float(np.max(values["lost"])), 4),
            "mean_share_retained": round(float(np.mean(values["retained"])), 4),
            "worst_share_retained": round(float(np.min(values["retained"])), 4),
        }
        for variant, values in by_variant.items()
    }
    # Ranked by the share still standing, which is comparable across variants.
    # Absolute loss is kept alongside because a reader expects to see it, not
    # because it is the right comparison: a variant scoring 0.39 on clean
    # frames cannot lose more than 0.39, so ranking by loss rewards a model for
    # having been weak to begin with.
    retained = {k: v["mean_share_retained"] for k, v in out["fragility"].items()}
    base_retained = retained.get("trained model", 1.0)
    # Differences smaller than this are not called a difference. The first run
    # put two variants 0.0004 apart and the summary duly named one of them the
    # most fragile, which was noise being reported as a finding.
    margin = 0.02
    worse = {
        k: round(base_retained - v, 4)
        for k, v in retained.items()
        if k != "trained model" and base_retained - v > margin
    }
    out["fragility_verdict"] = {
        "margin_treated_as_meaningful": margin,
        "trained_model_mean_share_retained": base_retained,
        "variants_measurably_more_fragile": worse,
        "reduction_increases_fragility": bool(worse),
        "note": (
            "Ranked by the share of clean performance still standing. Ranking "
            "by absolute loss instead would put the weakest variant first, "
            "because a model that scores little on clean frames has little "
            "left to lose."
        ),
    }
    return out
