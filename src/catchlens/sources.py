"""Where the images come from, and what is allowed to be done with them.

Two public object-detection datasets are used, deliberately from different
visual domains. A camera fitted to a fishing vessel looks at catch on a deck or
in a hopper; almost all public fish imagery was taken in water. Training on one
and testing on the other is the central risk for a vessel deployment, so both
are downloaded and the gap between them is measured rather than assumed.

Both datasets are redistributions of Roboflow Universe projects published on the
Hugging Face Hub under a Creative Commons licence, stored as parquet shards with
the images embedded. They are downloaded here, unchanged, and never redistributed
by this project.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import requests

DATA = Path(__file__).resolve().parents[2] / "data"

HUB = "https://huggingface.co"
API = "https://huggingface.co/api/datasets"


@dataclass(frozen=True)
class Source:
    """One dataset, and the terms it arrives under."""

    name: str
    repo: str
    licence: str
    domain: str
    note: str

    @property
    def directory(self) -> Path:
        return DATA / self.name


#: The two image domains. ``water`` is fish photographed in water; ``deck`` is
#: fish photographed out of water on a surface, which is what a vessel-mounted
#: catch camera sees.
IMAGE_SOURCES: tuple[Source, ...] = (
    Source(
        name="water",
        repo="Francesco/peixos-fish",
        licence="Creative Commons (declared 'cc' on the dataset card)",
        domain="fish photographed in water",
        note=(
            "A Roboflow Universe project redistributed on the Hugging Face Hub. "
            "Category 0 is a Roboflow placeholder supercategory and carries no "
            "real boxes, so it is dropped on load."
        ),
    ),
    Source(
        name="deck",
        repo="Francesco/fish-market-ggjso",
        licence="Creative Commons (declared 'cc' on the dataset card)",
        domain="fish photographed out of water on a surface",
        note=(
            "Fish laid out on a market surface. Not vessel footage, and this "
            "project does not pretend it is: it is the closest public stand-in "
            "for the out-of-water, overhead, artificially lit view a catch "
            "camera gets, and it is used only to measure the size of the "
            "domain gap, never to claim performance at sea."
        ),
    ),
)

#: Sources that were looked at and not used, with the reason. Kept in the code
#: so the choice can be checked rather than taken on trust.
REJECTED: tuple[tuple[str, str], ...] = (
    (
        "mieraehh/5_Malaysian_Fish_Species_in_Turbid_Water",
        "No licence declared on the dataset card. Turbid-water imagery would "
        "have been the better robustness domain, but an undeclared licence is "
        "not a licence.",
    ),
    (
        "Francesco/underwater-objects-5v7p8",
        "Mixed underwater objects rather than fish; the class list does not "
        "support a catch-counting task.",
    ),
    (
        "fishnet.ai",
        "Genuine electronic-monitoring footage from fishing vessels, which is "
        "exactly the right domain, but access is by request rather than open "
        "download, so it cannot be part of a pipeline anyone can re-run.",
    ),
    (
        "DeepFish (alzayats.github.io/DeepFish)",
        "Habitat-level classification and segmentation rather than instance "
        "boxes, and a single-archive download in the gigabytes.",
    ),
)


def _get(url: str, *, attempts: int = 4, timeout: int = 120) -> bytes:
    """Fetch a URL, retrying with a widening pause on transport failures."""
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            return response.content
        except Exception as error:  # pragma: no cover - network behaviour
            last = error
            time.sleep(2**attempt)
    raise RuntimeError(f"could not fetch {url}: {last}")


def shard_names(repo: str) -> list[str]:
    """List a dataset's parquet shards.

    The file names carry content hashes, so they are read from the Hub's own
    listing rather than guessed; a hard-coded name would rot the first time the
    dataset is republished.
    """
    listing = json.loads(_get(f"{API}/{repo}").decode("utf-8"))
    names = [
        entry["rfilename"]
        for entry in listing.get("siblings", [])
        if entry["rfilename"].endswith(".parquet")
    ]
    if not names:
        raise RuntimeError(f"{repo} lists no parquet shards")
    return sorted(names)


def fetch(source: Source) -> list[Path]:
    """Download one source's shards, skipping any already on disk."""
    source.directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name in shard_names(source.repo):
        target = source.directory / name.replace("/", "_")
        if not target.exists() or target.stat().st_size == 0:
            payload = _get(f"{HUB}/datasets/{source.repo}/resolve/main/{name}")
            target.write_bytes(payload)
        written.append(target)
    (source.directory / "SOURCE.txt").write_text(
        f"name:    {source.name}\n"
        f"repo:    {source.repo}\n"
        f"licence: {source.licence}\n"
        f"domain:  {source.domain}\n"
        f"note:    {source.note}\n"
    )
    return written


def fetch_all() -> dict[str, list[Path]]:
    """Download every image source."""
    return {source.name: fetch(source) for source in IMAGE_SOURCES}


def source(name: str) -> Source:
    """Look one source up by name."""
    for candidate in IMAGE_SOURCES:
        if candidate.name == name:
            return candidate
    raise KeyError(name)
