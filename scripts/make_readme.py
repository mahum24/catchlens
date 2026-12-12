"""The README, written from reports/report.json so it cannot drift from the result."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def load() -> dict:
    return json.loads((REPORTS / "report.json").read_text())


def _table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    head = "| " + " | ".join(title for title, _ in columns) + " |"
    rule = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for row in rows:
        cells = []
        for _, key in columns:
            value = row.get(key, "")
            if isinstance(value, float):
                cells.append(f"{value:.4g}")
            else:
                cells.append(str(value))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, rule, *body])


def build(report: dict) -> str:
    water = report["domains"]["water"]
    deck = report["domains"]["deck"]
    counting = report["counting"]
    species = report["species"]
    edge = report["edge"]["summary"]
    weather = report["weather"]
    band = report["bandwidth"]

    strict = {
        name: next(r for r in report["leakage"][name]["sensitivity"] if r["bits"] == 0)
        for name in ("water", "deck")
    }
    means = counting["summary"]["means"]
    network = means.get("the network", {})
    best_rule = min(
        means[m]["count_mae"]
        for m in means
        if m not in {"the network", "the labels themselves"}
    )
    species_means = species["summary"]["means"]

    clean_species = weather["species"][0]["balanced_accuracy"]
    worst = min(weather["species"][1:], key=lambda r: r["balanced_accuracy"])
    hardened = weather["trained_through_it"]["rows"]
    plain = weather["counting"]
    plain_mean = sum(r["count_mae"] for r in plain[1:]) / len(plain[1:])
    hardened_mean = sum(r["count_mae"] for r in hardened[1:]) / len(hardened[1:])

    species_entries = edge["species"]["entries"]
    base_entry = next(e for e in species_entries if e["variant"] == "trained model")
    int8 = next((e for e in species_entries if e["variant"] == "int8"), None)
    smallest = min(species_entries, key=lambda e: e["megabytes"])
    fastest = min(species_entries, key=lambda e: e["milliseconds_per_frame"])

    sweep = band["sweep"]
    busy = next(r for r in sweep if r["share_of_frames_with_fish"] == 0.2)
    feasible = band["feasibility"]

    lines: list[str] = []
    add = lines.append

    add("# CatchLens")
    add("")
    add(
        "Catch monitoring that runs on the vessel instead of in a data centre: "
        "a small network that counts fish in a frame, a second that tells "
        "nineteen species apart, and a measurement of what it costs to make "
        "both of them small enough for a boat."
    )
    add("")
    add(
        "The question underneath it is the one a fisheries technology company "
        "actually has to answer. Video analysis ashore is accurate and "
        "unaffordable, because every frame has to cross a satellite link that "
        "is sold by the megabyte. Analysis on the vessel is affordable and has "
        "to be proven -- on a processor with no graphics card, through spray, "
        "motion and failing light, with a model small enough to fit."
    )
    add("")
    add("Everything below is produced by `catchlens run` and written to "
        "`reports/report.json`. This page is generated from that file.")
    add("")

    add("## What the data is")
    add("")
    add(
        f"Two public, Creative Commons object-detection datasets, chosen "
        f"because they are different: **{water['images']:,} images of fish in "
        f"water** holding {water['objects']:,} annotated fish, and "
        f"**{deck['images']:,} images of fish out of water on a surface** "
        f"holding {deck['objects']:,}."
    )
    add("")
    add(
        f"They are not two versions of one problem. A water frame carries "
        f"{water['objects_per_image_mean']} objects on average and the median "
        f"one covers {water['median_object_share_of_frame']*100:.2f}% of the "
        f"frame; a surface frame carries {deck['objects_per_image_mean']} and "
        f"the median one covers {deck['median_object_share_of_frame']*100:.1f}%. "
        f"That is a factor of {deck['median_object_share_of_frame']/max(water['median_object_share_of_frame'],1e-9):.0f} "
        "in object size, and it is why the two tasks need different models "
        "rather than one model trained on both."
    )
    add("")
    add("![the two domains](reports/domains.png)")
    add("")

    add("### The published splits leak, so they are not used")
    add("")
    add(
        "Both datasets arrive with the publisher's own train, validation and "
        "test division. Every image was reduced to a 64-bit difference hash "
        "and near-identical images grouped. Requiring an exact hash match -- "
        "the strictest test available -- "
        f"**{strict['water']['images_in_crossing_groups']} images in the water "
        f"set and {strict['deck']['images_in_crossing_groups']} in the surface "
        "set turn out to have a copy of themselves on the other side of the "
        "published split.**"
    )
    add("")
    add(
        "That is enough to make a score on the published test set meaningless, "
        "so this project cuts its own splits by hash group instead, at a "
        "two-bit threshold, and never uses the published division. The full "
        "threshold sweep is in the report; grouping is single-linkage, so the "
        "looser rows chain and should be read as an upper bound rather than a "
        "count."
    )
    add("")

    add("## Counting a haul")
    add("")
    add(
        f"A {counting['parameters']:,}-parameter network with two heads: a "
        "heatmap saying where the fish are, and a separate head reading the "
        "whole frame to say how many. They are separate because at a quarter "
        "resolution two touching fish share a cell, so counting peaks "
        "undercounts a crowded frame -- exactly the frame that matters."
    )
    add("")
    add(
        _table(
            [{"method": k, **v} for k, v in means.items()],
            [("method", "method"), ("count error (fish/frame)", "count_mae"),
             ("point F1", "point_f1"), ("count bias", "count_bias")],
        )
    )
    add("")
    add(
        f"The network's count error is **{network.get('count_mae')} fish per "
        f"frame against {best_rule} for the best rule**, a "
        f"{counting['summary']['count_error_improvement']:.2f} fish "
        "improvement."
    )
    add("")
    add(
        "The last row is not a model. It is the labels themselves, put through "
        "the same peak finder and the same scoring code, and it is there "
        "because the representation has a ceiling: at a quarter resolution a "
        f"perfect answer still only scores a point F1 of "
        f"{counting['summary']['point_f1_ceiling']}. The network reaches "
        f"{counting['summary']['share_of_ceiling_reached']*100:.0f}% of what is "
        "available rather than of 1.0, and reporting it against 1.0 would have "
        "flattered it."
    )
    add("")
    add("![counting](reports/counting.png)")
    add("")
    cross = counting["cross_domain"]
    add(
        f"**It did not learn what a fish is.** Shown {cross['images']} frames "
        f"from the other domain, where the true count is "
        f"{cross['true_mean_count']}, it answers "
        f"{cross['predicted_mean_count']} on average. A counter trained on one "
        "visual domain is a counter for that domain, which is the single most "
        "important thing to know before putting one on a boat."
    )
    add("")

    add("## Telling the species apart")
    add("")
    add(
        f"A {species['parameters']:,}-parameter classifier over nineteen "
        "species. Reported as balanced accuracy as well as accuracy, because "
        "the rarest species here appears a tenth as often as the commonest and "
        "plain accuracy can be bought by ignoring it."
    )
    add("")
    add(
        _table(
            [{"method": k, **v} for k, v in species_means.items()],
            [("method", "method"), ("accuracy", "accuracy"),
             ("balanced accuracy", "balanced_accuracy"),
             ("worst class recall", "worst_class_recall")],
        )
    )
    add("")
    add("![species](reports/species.png)")
    add("")

    add("## What the sea costs")
    add("")
    add(
        "Ten simulated conditions, each at two strengths: motion blur from the "
        "vessel pitching, low light, the green cast of coastal water, spray on "
        "the housing, and the compression a narrow link forces. They are "
        "simulations, and the project says so rather than claiming they are "
        "sea trials."
    )
    add("")
    add(
        f"The species classifier falls from **{clean_species} balanced "
        f"accuracy on clean frames to {worst['balanced_accuracy']} under "
        f"{worst['condition']} at strength {worst['strength']}** -- its worst "
        "condition."
    )
    add("")
    add("![weather](reports/weather.png)")
    add("")
    add(
        f"Training the counter through the same conditions rather than on "
        f"clean frames changes its mean count error across them from "
        f"**{plain_mean:.2f} to {hardened_mean:.2f} fish per frame**."
    )
    add("")

    add("## Making it fit on the boat")
    add("")
    add(
        "Four reductions, each measured three ways at once -- how well it "
        "scores, how large it is, and how long one frame takes on a single "
        f"thread of {report['machine']['processor']} with the "
        f"{report['machine']['quantisation_backend']} backend."
    )
    add("")
    add(
        _table(
            species_entries,
            [("variant", "variant"), ("MB", "megabytes"),
             ("ms/frame", "milliseconds_per_frame"),
             ("balanced accuracy", "balanced_accuracy"),
             ("size vs trained", "size_against_trained"),
             ("speed vs trained", "speed_against_trained")],
        )
    )
    add("")
    add("![the trade-off](reports/edge.png)")
    add("")
    if int8 is not None:
        counting_entries = edge["counting"]["entries"]
        counting_int8 = next(
            (e for e in counting_entries if e["variant"] == "int8"), None
        )
        add(
            f"**Quantisation is a storage saving. Whether it is a speed saving "
            f"depends on the model.** Eight-bit weights take the classifier "
            f"from {base_entry['megabytes']} MB to {int8['megabytes']} MB -- "
            f"{1/max(int8['size_against_trained'],1e-9):.1f} times smaller -- "
            f"and run it at {int8['speed_against_trained']:.2f} times the speed "
            f"of the float model."
        )
        if counting_int8 is not None:
            add("")
            add(
                f"On the counter the same reduction gives "
                f"{1/max(counting_int8['size_against_trained'],1e-9):.1f} times "
                f"smaller at {counting_int8['speed_against_trained']:.2f} times "
                "the speed. So the two models, quantised the same way on the "
                "same processor with the same backend, land in different "
                + (
                    "places: one is slower and one is not."
                    if (int8["speed_against_trained"] < 1.0)
                    != (counting_int8["speed_against_trained"] < 1.0)
                    else "places by a wide margin."
                )
                + " Neither is a speed win. Anyone who assumes int8 means "
                "quicker has to measure it, on the processor they are shipping "
                "and on the model they are shipping."
            )
        add("")
    add(
        f"The smallest variant is **{smallest['variant']}** at "
        f"{smallest['megabytes']} MB; the fastest is **{fastest['variant']}** "
        f"at {fastest['milliseconds_per_frame']} ms per frame."
    )
    add("")

    add("### Does making it smaller make it more fragile?")
    add("")
    add(
        "The question the trade-off tables leave out. A variant that gives up "
        "one point of accuracy on clean frames and ten on wet ones has saved "
        "the company nothing."
    )
    add("")
    add(
        _table(
            [{"variant": k, **v} for k, v in edge["fragility"].items()],
            [("variant", "variant"),
             ("clean balanced accuracy", "clean_balanced_accuracy"),
             ("balanced accuracy lost", "mean_balanced_accuracy_lost"),
             ("share kept, mean", "mean_share_retained"),
             ("share kept, worst condition", "worst_share_retained")],
        )
    )
    add("")
    verdict = edge["fragility_verdict"]
    add(
        "Fragility is ranked by the **share of clean performance still "
        "standing**, not by how much was lost. Ranking by loss would put the "
        "weakest variant first, because a model that scores little on clean "
        "frames has little left to lose -- which is how the half-resolution "
        "variant came out looking like the robust one on the first run."
    )
    add("")
    worse = verdict["variants_measurably_more_fragile"]
    add(
        f"The full model keeps "
        f"{verdict['trained_model_mean_share_retained']*100:.0f}% of its clean "
        "balanced accuracy on average across the ten conditions. "
        + (
            "Measurably more fragile than it, by more than the "
            f"{verdict['margin_treated_as_meaningful']} margin treated as "
            "meaningful: "
            + ", ".join(f"**{k}**, which keeps {v:.3f} less" for k, v in worse.items())
            + "."
            if worse
            else "**No reduction is measurably more fragile than it** -- every "
            "difference falls inside the "
            f"{verdict['margin_treated_as_meaningful']} margin treated as "
            "meaningful, so none is reported as one."
        )
    )
    add("")
    add("![fragility](reports/fragility.png)")
    add("")

    add("## What it saves on the thing the company pays for")
    add("")
    add(
        f"A frame encodes to {band['frame']['median_bytes']/1000:.1f} kB at "
        f"quality {band['frame']['quality']}, measured rather than assumed. A "
        f"detection record -- when, how many, what, how sure, where -- is "
        f"{band['record']['bytes']} bytes."
    )
    add("")
    add(
        _table(
            sweep,
            [("frames holding fish", "share_of_frames_with_fish"),
             ("stream everything (MB/day)", "send every frame ashore"),
             ("clip on trigger (MB/day)", "send a clip when something happens"),
             ("analyse on board (MB/day)", "analyse on the vessel, send the result"),
             ("saving", "saving_against_streaming")],
        )
    )
    add("")
    add(
        f"At a busy deck -- a fifth of frames holding fish -- on-board analysis "
        f"sends **{busy['analyse on the vessel, send the result']} MB a day "
        f"against {busy['send every frame ashore']:.0f} MB**, a factor of "
        f"{busy['saving_against_streaming']:.0f}. Sending a clip on each "
        "trigger, the obvious middle option, stops helping at all once the deck "
        "is busy: ten-second clips at any real trigger rate saturate the day."
    )
    add("")
    add(
        "No airtime price is invented here. Satellite capacity is sold under "
        "commercial terms the company knows and this project does not, so cost "
        "is swept across a wide range of pounds per megabyte and the company "
        "substitutes its own figure."
    )
    add("")
    add("![bandwidth](reports/bandwidth.png)")
    add("")
    base_feasible = feasible.get("trained model", {})
    add(
        f"On one thread the full counter runs at "
        f"{base_feasible.get('milliseconds_per_frame')} ms per frame, which is "
        f"{base_feasible.get('share_of_one_core')*100:.1f}% of a one-frame-per-"
        f"second budget and allows up to "
        f"{base_feasible.get('highest_fps_on_one_core')} frames per second on a "
        "single core."
    )
    add("")

    add("## Running it")
    add("")
    add("```sh")
    add("python -m venv .venv && . .venv/bin/activate")
    add("pip install -e '.[deep,dev]'")
    add("catchlens fetch     # downloads both datasets")
    add("pytest -q           # the tests")
    add("catchlens run       # every experiment, writes reports/report.json")
    add("python scripts/make_charts.py")
    add("python scripts/make_readme.py")
    add("```")
    add("")
    add(
        "`scripts/run_all.sh` does all of it in order. The full run took "
        f"{report['seconds']/60:.0f} minutes on "
        f"{report['machine']['processor']}."
    )
    add("")

    add("## What is not claimed")
    add("")
    add(
        "- The surface images are a fish market, not a vessel deck. They stand "
        "in for the out-of-water, overhead view a catch camera gets, and they "
        "are used to measure the size of the domain gap, never to claim "
        "performance at sea."
    )
    add(
        "- The ten conditions are simulated. They are a way of asking which "
        "failure a model is least ready for, not a substitute for a sea trial."
    )
    add(
        "- Latency is measured on a laptop processor on one thread, which is a "
        "stand-in for a single-board computer, not the same thing. The report "
        "records the machine and the backend so the figures can be reproduced "
        "or replaced."
    )
    add(
        "- The occupancy of a real deck camera is unknown and is swept rather "
        "than guessed; a dataset of fish photographs cannot settle it."
    )
    add("")

    add("## Sources")
    add("")
    for source in report["sources"]:
        add(f"- **{source['name']}** -- `{source['repo']}`, {source['licence']}. {source['note']}")
    add("")
    add("Looked at and not used:")
    add("")
    for rejected in report["sources_rejected"]:
        add(f"- `{rejected['source']}` -- {rejected['why']}")
    add("")
    return "\n".join(lines)


def main() -> None:
    text = build(load())
    (ROOT / "README.md").write_text(text)
    print(f"wrote README.md, {len(text.split())} words")


if __name__ == "__main__":
    main()
