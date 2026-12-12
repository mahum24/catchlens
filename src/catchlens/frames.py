"""Reading the two image domains, and auditing what the publisher's split hides.

Both datasets arrive as parquet shards with the JPEG bytes embedded and the
publisher's own train / validation / test division encoded in the shard names.
That division is respected rather than re-cut, because re-cutting a Roboflow
export is how augmented copies of one photograph end up on both sides of a
split.

Respecting it is not the same as trusting it, so :func:`duplicate_report`
checks it: every image is reduced to a difference hash and near-identical
images are grouped. If a group spans two splits, the publisher's own division
leaks, and the number is reported instead of being discovered later as an
unexplained score.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from . import sources

#: Roboflow exports carry a placeholder supercategory at index 0 that holds no
#: real annotations. Every real class is numbered from 1.
PLACEHOLDER_CATEGORY = 0

#: Class names, read from the dataset cards and recorded here so a change in
#: the published label order is caught by a test rather than silently relabelling
#: every result.
CLASS_NAMES: dict[str, dict[int, str]] = {
    "water": {1: "peix", 2: "taca"},
    "deck": {
        1: "aair", 2: "boal", 3: "chapila", 4: "deshi puti", 5: "foli",
        6: "ilish", 7: "kal baush", 8: "katla", 9: "koi", 10: "magur",
        11: "mrigel", 12: "pabda", 13: "pangas", 14: "puti", 15: "rui",
        16: "shol", 17: "taki", 18: "tara baim", 19: "telapiya",
    },
}

#: The one class in ``water`` that is a fish. ``taca`` marks a blemish, not an
#: animal, and counting it as a fish would inflate every catch count.
FISH_CATEGORY = 1

SPLIT_PATTERN = re.compile(r"data_(train|validation|test)-")

#: Two images whose difference hashes differ by at most this many bits are
#: treated as the same photograph. Chosen at 64-bit hash length; the sweep in
#: :func:`duplicate_sensitivity` shows the finding does not depend on it.
DUPLICATE_BITS = 4


@dataclass(frozen=True)
class Frame:
    """One annotated image, identified by where it sits on disk."""

    domain: str
    shard: Path
    row: int
    image_id: int
    split: str
    width: int
    height: int
    boxes: np.ndarray          # (n, 4) as x, y, w, h in pixels
    categories: np.ndarray     # (n,) integer class ids, placeholder removed

    @property
    def count(self) -> int:
        """How many real objects are annotated."""
        return int(len(self.categories))

    def fish_count(self) -> int:
        """How many of them are fish."""
        if self.domain == "water":
            return int((self.categories == FISH_CATEGORY).sum())
        return self.count


def shards(domain: str) -> list[Path]:
    """The parquet shards of one domain, in a stable order."""
    directory = sources.source(domain).directory
    found = sorted(directory.glob("*.parquet"))
    if not found:
        raise FileNotFoundError(
            f"no shards for {domain!r}; run `catchlens fetch` first"
        )
    return found


def split_of(shard: Path) -> str:
    """Which published split a shard belongs to."""
    match = SPLIT_PATTERN.search(shard.name)
    if match is None:
        raise ValueError(f"cannot read a split from {shard.name!r}")
    return match.group(1)


def frames(domain: str) -> list[Frame]:
    """Every annotated image in a domain, without decoding any pixels."""
    out: list[Frame] = []
    for shard in shards(domain):
        split = split_of(shard)
        table = pq.read_table(
            shard, columns=["image_id", "width", "height", "objects"]
        ).to_pylist()
        for row, record in enumerate(table):
            objects = record["objects"]
            categories = np.asarray(objects["category"], dtype=int)
            boxes = np.asarray(objects["bbox"], dtype=float).reshape(-1, 4)
            keep = categories != PLACEHOLDER_CATEGORY
            out.append(
                Frame(
                    domain=domain,
                    shard=shard,
                    row=row,
                    image_id=int(record["image_id"]),
                    split=split,
                    width=int(record["width"]),
                    height=int(record["height"]),
                    boxes=boxes[keep],
                    categories=categories[keep],
                )
            )
    return out


@lru_cache(maxsize=8)
def _image_column(shard: str) -> list:
    """The image column of one shard, held so a pass over it decodes once."""
    return pq.read_table(Path(shard), columns=["image"]).column("image").to_pylist()


def load_image(frame: Frame) -> Image.Image:
    """Decode one frame's pixels."""
    payload = _image_column(str(frame.shard))[frame.row]
    return Image.open(io.BytesIO(payload["bytes"])).convert("RGB")


def release() -> None:
    """Drop the decoded shard cache, which is large."""
    _image_column.cache_clear()


def forget_hashes() -> None:
    """Drop the held hashes, for a test that needs them recomputed."""
    _HASH_CACHE.clear()


def difference_hash(image: Image.Image, side: int = 8) -> int:
    """A 64-bit difference hash: each bit says whether a pixel beats its right neighbour.

    Robust to the recompression and mild colour shifts that an augmented copy
    goes through, and cheap enough to run over every image in both domains.
    """
    small = np.asarray(
        image.convert("L").resize((side + 1, side), Image.BILINEAR), dtype=np.int16
    )
    bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming(left: int, right: int) -> int:
    """How many bits two hashes differ by."""
    return int(bin(left ^ right).count("1"))


_HASH_CACHE: dict[str, list[tuple[Frame, int]]] = {}


def hashes(domain: str) -> list[tuple[Frame, int]]:
    """Every frame in a domain with its difference hash.

    Held after the first call. Hashing a domain means decoding every JPEG in
    it, which for ``deck`` is a gigabyte of parquet; the audit sweeps several
    thresholds over the same hashes, and recomputing them per threshold made
    that sweep five times its necessary cost.
    """
    if domain in _HASH_CACHE:
        return _HASH_CACHE[domain]
    all_frames = frames(domain)
    store = sources.source(domain).directory / "hashes.npy"
    if store.exists():
        saved = np.load(store)
        if len(saved) == len(all_frames):
            out = list(zip(all_frames, (int(v) for v in saved)))
            _HASH_CACHE[domain] = out
            return out
    values: list[int] = []
    for frame in all_frames:
        values.append(difference_hash(load_image(frame)))
    release()
    np.save(store, np.asarray(values, dtype=np.uint64))
    out = list(zip(all_frames, values))
    _HASH_CACHE[domain] = out
    return out


#: A lookup table of set-bit counts, one entry per byte value.
_POPCOUNT = np.array([bin(value).count("1") for value in range(256)], dtype=np.uint8)


def _as_bytes(values: list[int]) -> np.ndarray:
    """Hashes as an ``(n, 8)`` array of bytes, for counting differing bits in bulk."""
    array = np.asarray(values, dtype=np.uint64)
    return np.stack([((array >> np.uint64(8 * i)) & np.uint64(0xFF)).astype(np.uint8)
                     for i in range(8)], axis=1)


def _group(pairs: list[tuple[Frame, int]], bits: int) -> list[list[Frame]]:
    """Group frames whose hashes are within ``bits`` of each other.

    Exact hash equality is handled first, which is the common case and costs
    nothing; only the distinct hashes are then compared. That comparison is
    done as array arithmetic over a table of set-bit counts rather than one
    Python call per pair: the larger domain holds about eighteen thousand
    distinct hashes, which is a hundred and sixty million pairs, and the
    straightforward loop over them did not finish in a quarter of an hour.

    Grouping is single-linkage, so at a loose threshold a chain of slightly
    different images can be merged into one large group. That is a property of
    the method, not a measurement, and the reports say so.
    """
    buckets: dict[int, list[Frame]] = {}
    for frame, value in pairs:
        buckets.setdefault(value, []).append(frame)

    keys = list(buckets)
    parent = list(range(len(keys)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    if bits > 0 and len(keys) > 1:
        table = _as_bytes(keys)
        block = 512
        for start in range(0, len(keys), block):
            chunk = table[start : start + block]
            # Only the upper triangle is needed, so each chunk is compared
            # against itself and everything after it.
            differing = _POPCOUNT[np.bitwise_xor(chunk[:, None, :], table[None, start:, :])]
            close = differing.sum(axis=2) <= bits
            rows, columns = np.nonzero(close)
            for row, column in zip(rows, columns):
                left, right = start + int(row), start + int(column)
                if left != right:
                    union(left, right)

    merged: dict[int, list[Frame]] = {}
    for index, key in enumerate(keys):
        merged.setdefault(find(index), []).extend(buckets[key])
    return list(merged.values())


def duplicate_report(domain: str, bits: int = DUPLICATE_BITS) -> dict:
    """Does the publisher's own split keep copies of one photograph together?"""
    pairs = hashes(domain)
    groups = _group(pairs, bits)
    crossing = [g for g in groups if len({f.split for f in g}) > 1]
    sizes = [len(g) for g in groups]
    return {
        "images": len(pairs),
        "distinct_photographs": len(groups),
        "largest_group": max(sizes) if sizes else 0,
        "mean_group_size": round(float(np.mean(sizes)), 3) if sizes else 0.0,
        "groups_crossing_a_split": len(crossing),
        "images_in_crossing_groups": int(sum(len(g) for g in crossing)),
        "bits": bits,
    }


def duplicate_sensitivity(domain: str, bits: tuple[int, ...] = (0, 2, 4, 6)) -> list[dict]:
    """The same audit at several thresholds, so the finding is not an artefact of one."""
    pairs = hashes(domain)
    out = []
    for value in bits:
        groups = _group(pairs, value)
        crossing = [g for g in groups if len({f.split for f in g}) > 1]
        out.append(
            {
                "bits": value,
                "distinct_photographs": len(groups),
                "groups_crossing_a_split": len(crossing),
                "images_in_crossing_groups": int(sum(len(g) for g in crossing)),
            }
        )
    return out


def summarise(domain: str) -> dict:
    """Shape of one domain: how many images, how many objects, how crowded."""
    all_frames = frames(domain)
    counts = np.array([f.count for f in all_frames])
    areas: list[float] = []
    for frame in all_frames:
        if frame.count:
            areas.extend((frame.boxes[:, 2] * frame.boxes[:, 3]).tolist())
    per_split: dict[str, int] = {}
    for frame in all_frames:
        per_split[frame.split] = per_split.get(frame.split, 0) + 1
    classes: dict[str, int] = {}
    for frame in all_frames:
        for category in frame.categories:
            name = CLASS_NAMES[domain].get(int(category), str(category))
            classes[name] = classes.get(name, 0) + 1
    side = float(np.sqrt(np.median(areas))) if areas else 0.0
    return {
        "images": len(all_frames),
        "objects": int(counts.sum()),
        "images_with_no_object": int((counts == 0).sum()),
        "objects_per_image_mean": round(float(counts.mean()), 3),
        "objects_per_image_max": int(counts.max()) if len(counts) else 0,
        "median_object_side_pixels": round(side, 1),
        "median_object_share_of_frame": round(
            float(np.median(areas)) / (640 * 640), 5
        ) if areas else 0.0,
        "published_split": per_split,
        "classes": dict(sorted(classes.items(), key=lambda kv: -kv[1])),
    }


#: Threshold used when cutting this project's own splits. Deliberately stricter
#: than :data:`DUPLICATE_BITS`: single-linkage grouping chains at loose
#: thresholds, and a split should be cut on evidence that is certain rather
#: than on evidence that is merely suggestive.
SPLIT_BITS = 2


def groups(domain: str, bits: int = SPLIT_BITS) -> list[list[Frame]]:
    """Frames grouped so that near-identical photographs stay together."""
    return _group(hashes(domain), bits)


def grouped_split(
    domain: str,
    *,
    shares: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 0,
    bits: int = SPLIT_BITS,
) -> dict[str, list[Frame]]:
    """Cut train / validation / test so no photograph appears in two of them.

    The publisher's own division is not used, because :func:`duplicate_report`
    shows copies of the same photograph crossing it. Groups are shuffled whole
    and dealt into the three parts by image count, largest group first, so the
    shares come out close even when one group is much bigger than the rest.
    """
    if not np.isclose(sum(shares), 1.0):
        raise ValueError("shares must add to 1")

    blocks = groups(domain, bits)
    order = np.random.default_rng(seed).permutation(len(blocks))
    blocks = sorted((blocks[i] for i in order), key=len, reverse=True)

    names = ("train", "validation", "test")
    total = sum(len(b) for b in blocks)
    targets = {name: share * total for name, share in zip(names, shares)}
    out: dict[str, list[Frame]] = {name: [] for name in names}
    for block in blocks:
        short = max(names, key=lambda n: targets[n] - len(out[n]))
        out[short].extend(block)
        targets[short] -= 0  # targets are fixed; the deficit drives the choice
    return out
