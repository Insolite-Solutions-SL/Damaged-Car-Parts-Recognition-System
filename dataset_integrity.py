"""Shared dataset-integrity toolkit for YOLO training repositories.

VENDORED COPY. The very same file lives in three repositories and the copies MUST stay
byte-identical (verify with ``shasum -a 256``):

    Damaged-Car-Parts-Recognition-System/dataset_integrity.py
    License-Plate-Recognition-System/dataset_integrity.py
    Hood-Classifier-Training/scripts/dataset_integrity.py

Only the standard library, numpy (>=1.23) and Pillow are used, so the module runs on the
training box without extra dependencies.

What it provides
----------------
* Image fingerprints: MD5, 64-bit perceptual hash (pHash, imagehash-compatible), the pHash of
  the horizontally mirrored image, and a 32x32 zero-mean thumbnail used for NCC confirmation.
* ``build_groups``: union-find over exact, near-identical (mirror aware) and Roboflow-stem links.
  It yields leakage-free "groups" (the unit that must never be split) and a cross-source
  deduplication decision.
* ``assign_splits``: deterministic, seeded, group-aware split (``resplit``) or "train wins"
  (``preserve``).
* ``leakage_report``: recomputes train/held-out leakage independently of the grouping.
* ``find_label_conflicts``: the same photo carrying different labels.
* ``normalize_label_lines``: YOLO label cleanup (polygons and mixed files become 5-token boxes).
* ``check_output_dir``: guards against writing into (or over) the wrong directory.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from multiprocessing import Pool
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

__version__ = "1.0.0"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


@dataclass
class IntegrityConfig:
    """Every threshold of the toolkit. It is serialised into each integrity report."""

    phash_threshold: int = 4  # max Hamming distance (of 64) to link two images
    ncc_min: float = 0.95  # min thumbnail correlation to call a link "near-identical"
    mirror_aware: bool = True  # also link horizontally mirrored copies
    link_stems: bool = True  # link images sharing a Roboflow stem
    stem_dedup: bool = True  # dedup cross-source copies that share a non-generic stem
    seed: int = 0
    split_mode: str = "resplit"  # "resplit" or "preserve"
    ratios: Tuple[float, ...] = (0.7, 0.2, 0.1)
    source_priority: Optional[List[str]] = None  # first = wins dedup; None = order of appearance

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["ratios"] = list(self.ratios)
        return d


# --------------------------------------------------------------------------------------
# Stems
# --------------------------------------------------------------------------------------

_RF_STEM = re.compile(r"^(.*?)_(jpg|jpeg|png|bmp|webp)\.rf\.[0-9a-f]+$", re.IGNORECASE)
_GENERIC_STEM = re.compile(
    r"^(images?|img|image|download|unnamed|photo|pic|picture)?[-_ ]*\(?\d{0,3}\)?-?$",
    re.IGNORECASE,
)


def roboflow_stem(filename: str, source_tags: Iterable[str] = ()) -> Tuple[str, bool]:
    """Return ``(stem, is_roboflow)`` for an image file name.

    A Roboflow export names every augmentation ``<original>_<ext>.rf.<hash>``; the stem is
    ``<original>``. For other names the stem is the file name without extension.

    ``source_tags`` lists the ``<source>__`` prefixes that a merge tool adds to its output
    names; those are stripped first. Prefixes are NOT guessed: raw Roboflow names may
    legitimately contain ``__``.
    """
    base = os.path.splitext(os.path.basename(filename))[0]
    for tag in source_tags:
        prefix = f"{tag}__"
        if base.startswith(prefix):
            base = base[len(prefix):]
            break
    m = _RF_STEM.match(base)
    if m:
        return m.group(1), True
    return base, False


def is_generic_stem(stem: str) -> bool:
    """True for stems that collide across unrelated photos (``images``, ``img-4-``, ``1``...).

    Generic stems still group images (so they never straddle splits) but are never used to
    drop a file or to declare two files the same photo.
    """
    return len(stem) < 4 or bool(_GENERIC_STEM.match(stem))


# --------------------------------------------------------------------------------------
# Fingerprints
# --------------------------------------------------------------------------------------

_N = 32
_LOW = 8
_DCT = np.cos(np.pi * np.arange(_N)[:, None] * (2 * np.arange(_N)[None, :] + 1) / (2 * _N))
_MIRROR_SIGN = np.where(np.arange(_LOW) % 2 == 0, 1.0, -1.0)[None, :]
_LANCZOS = getattr(Image, "Resampling", Image).LANCZOS


def _pack_bits(bits: np.ndarray) -> int:
    return int(np.packbits(bits.reshape(-1).astype(np.uint8)).view(">u8")[0])


def _hash_from_low(low: np.ndarray) -> int:
    return _pack_bits(low > np.median(low))


def fingerprint_image(path: str) -> Dict[str, Any]:
    """Fingerprint one image file. Top level so that it can be pickled by ``multiprocessing``.

    Returns ``md5``, ``width``, ``height``, ``phash``, ``phash_mirror`` (pHash of the
    horizontally flipped image) and ``thumb`` (32x32 grayscale, zero-mean, unit-norm,
    float32, flattened). On failure returns ``{"error": "..."}``.

    EXIF orientation is deliberately NOT applied, so that fingerprints match what the
    training loader sees.
    """
    try:
        with open(path, "rb") as fh:
            data = fh.read()
        md5 = hashlib.md5(data).hexdigest()
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            width, height = im.size
            gray = im.convert("L").resize((_N, _N), _LANCZOS)
        pixels = np.asarray(gray, dtype=np.float64)
        low = (_DCT @ pixels @ _DCT.T)[:_LOW, :_LOW]
        centred = pixels - pixels.mean()
        norm = np.linalg.norm(centred)
        if norm > 0:
            centred = centred / norm
        return {
            "md5": md5,
            "width": int(width),
            "height": int(height),
            "phash": _hash_from_low(low),
            "phash_mirror": _hash_from_low(low * _MIRROR_SIGN),
            "thumb": centred.astype(np.float32).reshape(-1),
        }
    except Exception as exc:  # noqa: BLE001 - any decode problem means "unreadable"
        return {"error": repr(exc)[:200]}


_M1 = np.uint64(0x5555555555555555)
_M2 = np.uint64(0x3333333333333333)
_M4 = np.uint64(0x0F0F0F0F0F0F0F0F)
_H01 = np.uint64(0x0101010101010101)


def popcount64(x: np.ndarray) -> np.ndarray:
    """Vectorised population count of uint64 values (numpy 1.x has no ``bitwise_count``)."""
    x = np.asarray(x, dtype=np.uint64)
    x = x - ((x >> np.uint64(1)) & _M1)
    x = (x & _M2) + ((x >> np.uint64(2)) & _M2)
    x = (x + (x >> np.uint64(4))) & _M4
    return (x * _H01) >> np.uint64(56)


def hamming(a: int, b: int) -> int:
    return bin(int(a) ^ int(b)).count("1")


def near_pairs(
    a: np.ndarray, b: np.ndarray, max_dist: int, same: bool = False, chunk: int = 256
) -> List[Tuple[int, int, int]]:
    """Brute-force ``(i, j, dist)`` with ``hamming(a[i], b[j]) <= max_dist``.

    With ``same=True`` ``a`` and ``b`` are the same array and only ``i < j`` is returned.
    Chunked over rows; fine up to roughly 150k images.
    """
    a = np.asarray(a, dtype=np.uint64)
    b = np.asarray(b, dtype=np.uint64)
    out: List[Tuple[int, int, int]] = []
    if len(a) == 0 or len(b) == 0:
        return out
    limit = np.uint64(max_dist)
    for start in range(0, len(a), chunk):
        cols = b[start:] if same else b
        offset = start if same else 0
        dist = popcount64(a[start:start + chunk, None] ^ cols[None, :])
        ii, jj = np.nonzero(dist <= limit)
        for i, j in zip(ii.tolist(), jj.tolist()):
            gi, gj = start + i, offset + j
            if same and gj <= gi:
                continue
            out.append((gi, gj, int(dist[i, j])))
    return out


# --------------------------------------------------------------------------------------
# Items
# --------------------------------------------------------------------------------------


@dataclass
class Item:
    """One image of one source dataset.

    ``filename`` identifies the image inside its source (a bare file name, or a relative path
    when names can repeat across folders). Fingerprint fields are filled by ``fingerprint_items``.
    """

    source: str
    split: str
    path: str
    filename: Optional[str] = None
    md5: str = ""
    width: int = 0
    height: int = 0
    phash: int = 0
    phash_mirror: int = 0
    thumb: Optional[np.ndarray] = field(default=None, repr=False)
    error: str = ""
    stem: str = field(init=False, default="")
    is_roboflow: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        if self.filename is None:
            self.filename = os.path.basename(self.path)
        self.stem, self.is_roboflow = roboflow_stem(os.path.basename(self.filename))

    @property
    def sort_key(self) -> Tuple[str, str, str, str]:
        return (self.source, self.split, self.filename or "", self.path)

    @property
    def area(self) -> int:
        return self.width * self.height


def fingerprint_items(items: Sequence[Item], workers: int = 0) -> Tuple[List[Item], List[Item]]:
    """Fill the fingerprint fields of ``items``.

    Returns ``(readable, unreadable)``; unreadable items carry the reason in ``error``.
    ``workers`` > 1 uses a process pool (the caller script needs an ``if __name__ ==
    "__main__"`` guard on spawn platforms).
    """
    paths = [it.path for it in items]
    if workers and workers > 1 and len(paths) > 1:
        with Pool(workers) as pool:
            results = pool.map(fingerprint_image, paths, chunksize=32)
    else:
        results = [fingerprint_image(p) for p in paths]
    readable: List[Item] = []
    unreadable: List[Item] = []
    for it, fp in zip(items, results):
        if "error" in fp:
            it.error = fp["error"]
            unreadable.append(it)
            continue
        it.md5, it.width, it.height = fp["md5"], fp["width"], fp["height"]
        it.phash, it.phash_mirror, it.thumb = fp["phash"], fp["phash_mirror"], fp["thumb"]
        readable.append(it)
    return readable, unreadable


# --------------------------------------------------------------------------------------
# Grouping and deduplication
# --------------------------------------------------------------------------------------


class _UnionFind:
    """Union-find whose root is always the smallest member (deterministic)."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


@dataclass
class Grouping:
    """Result of ``build_groups``; every list is indexed like the ``items`` passed in.

    * ``group_of``: the unit that must never straddle splits (all links, including unconfirmed
      near matches and generic stems).
    * ``photo_of``: "same photo" components (exact, confirmed near-identical, non-generic stem).
    * ``keep`` / ``drop_reason``: deduplication outcome.
    """

    group_of: List[int]
    photo_of: List[int]
    keep: List[bool]
    drop_reason: Dict[int, str]
    stats: Dict[str, Any]


_REASON_ORDER = ("exact_md5", "near_identical", "mirror_near_identical", "stem")


def build_groups(items: Sequence[Item], cfg: Optional[IntegrityConfig] = None) -> Grouping:
    """Link, group and deduplicate ``items`` (all of them must be fingerprinted)."""
    cfg = cfg or IntegrityConfig()
    n = len(items)
    for it in items:
        if it.thumb is None:
            raise ValueError(f"item {it.path!r} has no fingerprint; run fingerprint_items first")
    order = sorted(range(n), key=lambda i: items[i].sort_key)
    s = [items[i] for i in order]  # sorted view; "rank" = position in this list
    src = [x.source for x in s]

    appearance: List[str] = []
    for it in items:
        if it.source not in appearance:
            appearance.append(it.source)
    priority = list(cfg.source_priority or []) + [a for a in appearance if a not in (cfg.source_priority or [])]
    prio = {name: k for k, name in enumerate(priority)}

    ufg, ufp, ufd = _UnionFind(n), _UnionFind(n), _UnionFind(n)
    kinds: Dict[int, set] = defaultdict(set)  # rank -> cross-source/exact link kinds
    stats: Dict[str, Any] = {}

    # exact duplicates (any source)
    by_md5: Dict[str, List[int]] = defaultdict(list)
    for r, x in enumerate(s):
        by_md5[x.md5].append(r)
    md5_extra = 0
    for members in by_md5.values():
        for r in members[1:]:
            for uf in (ufg, ufp, ufd):
                uf.union(members[0], r)
            md5_extra += 1
        if len(members) > 1:
            for r in members:
                kinds[r].add("exact_md5")
    stats["exact_md5_extra_files"] = md5_extra

    # near-identical, direct
    ph = np.array([x.phash for x in s], dtype=np.uint64)
    phm = np.array([x.phash_mirror for x in s], dtype=np.uint64)
    thumbs = np.stack([x.thumb for x in s]) if n else np.zeros((0, _N * _N), np.float32)
    flipped = thumbs.reshape(n, _N, _N)[:, :, ::-1].reshape(n, -1) if n else thumbs

    direct = near_pairs(ph, ph, cfg.phash_threshold, same=True)
    confirmed = unconfirmed = cross_links = 0
    for i, j, _ in direct:
        ufg.union(i, j)
        if float(thumbs[i] @ thumbs[j]) >= cfg.ncc_min:
            confirmed += 1
            ufp.union(i, j)
            if src[i] != src[j]:
                ufd.union(i, j)
                kinds[i].add("near_identical")
                kinds[j].add("near_identical")
                cross_links += 1
        else:
            unconfirmed += 1
    stats["phash_direct_pairs"] = len(direct)
    stats["phash_direct_confirmed"] = confirmed
    stats["phash_direct_unconfirmed"] = unconfirmed

    # near-identical, mirrored
    mirror_confirmed = 0
    if cfg.mirror_aware:
        mirror: Dict[Tuple[int, int], int] = {}
        for i, j, d in near_pairs(ph, phm, cfg.phash_threshold):
            if i != j:
                key = (min(i, j), max(i, j))
                mirror[key] = min(d, mirror.get(key, d))
        for (i, j) in sorted(mirror):
            if float(thumbs[i] @ flipped[j]) >= cfg.ncc_min:
                mirror_confirmed += 1
                for uf in (ufg, ufp):
                    uf.union(i, j)
                if src[i] != src[j]:
                    ufd.union(i, j)
                    kinds[i].add("mirror_near_identical")
                    kinds[j].add("mirror_near_identical")
                    cross_links += 1
    stats["phash_mirror_confirmed"] = mirror_confirmed
    stats["cross_source_near_identical_links"] = cross_links

    # Roboflow stems
    cross_stem_groups = generic_stem_groups = 0
    if cfg.link_stems:
        by_stem: Dict[str, List[int]] = defaultdict(list)
        for r, x in enumerate(s):
            by_stem[x.stem].append(r)
        for stem in sorted(by_stem):
            members = by_stem[stem]
            if len(members) < 2 or not any(s[r].is_roboflow for r in members):
                continue
            for r in members[1:]:
                ufg.union(members[0], r)
            if is_generic_stem(stem):
                generic_stem_groups += 1
                continue
            for r in members[1:]:
                ufp.union(members[0], r)
            if cfg.stem_dedup and len({src[r] for r in members}) > 1:
                cross_stem_groups += 1
                for r in members:
                    ufd.union(members[0], r)
                    kinds[r].add("stem")
    stats["cross_source_stem_groups"] = cross_stem_groups
    stats["generic_stem_groups_linked"] = generic_stem_groups

    # dedup: keep every distinct-md5 file of the winning source of each component
    comps: Dict[int, List[int]] = defaultdict(list)
    for r in range(n):
        comps[ufd.find(r)].append(r)
    keep_rank = [True] * n
    reason_rank: Dict[int, str] = {}
    for members in comps.values():
        if len(members) == 1:
            continue
        winner = min(prio[src[r]] for r in members)
        seen: set = set()
        for r in members:  # ascending rank == ascending sort key
            if prio[src[r]] == winner and s[r].md5 not in seen:
                seen.add(s[r].md5)
                continue
            keep_rank[r] = False
            if prio[src[r]] == winner:
                reason_rank[r] = "exact_md5"
            else:
                reason_rank[r] = next((k for k in _REASON_ORDER if k in kinds[r]), "component")

    def relabel(uf: _UnionFind) -> List[int]:
        ids: Dict[int, int] = {}
        out_rank = []
        for r in range(n):
            out_rank.append(ids.setdefault(uf.find(r), len(ids)))
        return out_rank

    g_rank, p_rank = relabel(ufg), relabel(ufp)
    group_of, photo_of, keep = [0] * n, [0] * n, [True] * n
    drop_reason: Dict[int, str] = {}
    for r, orig in enumerate(order):
        group_of[orig], photo_of[orig], keep[orig] = g_rank[r], p_rank[r], keep_rank[r]
        if not keep_rank[r]:
            drop_reason[orig] = reason_rank[r]

    kept_sizes = Counter(Counter(group_of[i] for i in range(n) if keep[i]).values())
    dropped_by_source = Counter(items[i].source for i in drop_reason)
    stats.update(
        {
            "dropped_total": len(drop_reason),
            "dropped_by_source": dict(sorted(dropped_by_source.items())),
            "groups": sum(kept_sizes.values()),
            "max_group_size": max(kept_sizes) if kept_sizes else 0,
            "group_size_hist": {str(k): v for k, v in sorted(kept_sizes.items())},
            "source_priority": priority,
        }
    )
    return Grouping(group_of, photo_of, keep, drop_reason, stats)


# --------------------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------------------


def _normalise_ratios(ratios: Any, names: Sequence[str]) -> List[float]:
    if isinstance(ratios, dict):
        vals = [float(ratios[nm]) for nm in names]
    else:
        vals = [float(r) for r in ratios]
    if len(vals) != len(names) or any(v < 0 for v in vals) or sum(vals) <= 0:
        raise ValueError(f"ratios {ratios!r} do not match splits {tuple(names)!r}")
    total = sum(vals)
    return [v / total for v in vals]


def assign_splits(
    items: Sequence[Item],
    grouping: Grouping,
    mode: str = "resplit",
    ratios: Any = (0.7, 0.2, 0.1),
    seed: int = 0,
    names: Sequence[str] = ("train", "valid", "test"),
) -> Dict[int, str]:
    """Map every kept item index to a split name. A group never straddles splits.

    * ``resplit``: groups (ordered by their smallest member key, then shuffled with
      ``random.Random(seed)``) go greedily to the split with the largest remaining deficit.
    * ``preserve``: "train wins": the group goes to the earliest of ``names`` that any member
      came from in its source.

    The result depends only on the item set, never on the order of ``items``.
    """
    groups: Dict[int, List[int]] = defaultdict(list)
    for i, it in enumerate(items):
        if grouping.keep[i]:
            groups[grouping.group_of[i]].append(i)
    ordered = sorted(groups.values(), key=lambda g: min(items[i].sort_key for i in g))
    split_of: Dict[int, str] = {}
    if mode == "preserve":
        rank = {nm: k for k, nm in enumerate(names)}
        for g in ordered:
            unknown = {items[i].split for i in g if items[i].split not in rank}
            if unknown:
                raise ValueError(f"unknown source split(s) {sorted(unknown)} (expected {tuple(names)})")
            chosen = names[min(rank[items[i].split] for i in g)]
            for i in g:
                split_of[i] = chosen
        return split_of
    if mode != "resplit":
        raise ValueError(f"unknown split mode {mode!r}")
    fractions = _normalise_ratios(ratios, names)
    random.Random(seed).shuffle(ordered)
    total = sum(len(g) for g in ordered)
    filled = [0] * len(names)
    for g in ordered:
        deficits = [fractions[k] * total - filled[k] for k in range(len(names))]
        k = max(range(len(names)), key=lambda q: (deficits[q], -q))
        filled[k] += len(g)
        for i in g:
            split_of[i] = names[k]
    return split_of


# --------------------------------------------------------------------------------------
# Leakage and label conflicts
# --------------------------------------------------------------------------------------


def _min_distance(held: np.ndarray, train: np.ndarray, chunk: int = 256) -> np.ndarray:
    out = np.full(len(held), 64, dtype=np.int64)
    if len(train) == 0:
        return out
    for s in range(0, len(held), chunk):
        out[s:s + chunk] = popcount64(held[s:s + chunk, None] ^ train[None, :]).min(axis=1)
    return out


def leakage_report(
    items: Sequence[Item],
    split_of: Dict[int, str],
    cfg: Optional[IntegrityConfig] = None,
    train: str = "train",
) -> Dict[str, Dict[str, Any]]:
    """Recompute how many held-out images have a counterpart in ``train``.

    Per held-out split: ``n``, ``md5``, ``stem``, ``phash_le_t``, ``mirror_confirmed``, ``any``,
    ``pct`` and the informational ``phash_le_t_plus_2``. ``any`` is 0 after ``assign_splits``
    by construction; callers should treat a non-zero value as a bug.
    """
    cfg = cfg or IntegrityConfig()
    by_split: Dict[str, List[int]] = defaultdict(list)
    for i, name in split_of.items():
        by_split[name].append(i)
    tr = sorted(by_split.get(train, []))
    tr_md5 = {items[i].md5 for i in tr}
    tr_stems = {items[i].stem for i in tr}
    rf_stems = {items[i].stem for i in split_of if items[i].is_roboflow}
    tr_ph = np.array([items[i].phash for i in tr], dtype=np.uint64)
    tr_phm = np.array([items[i].phash_mirror for i in tr], dtype=np.uint64)
    tr_flip = (
        np.stack([items[i].thumb for i in tr]).reshape(len(tr), _N, _N)[:, :, ::-1].reshape(len(tr), -1)
        if tr
        else None
    )
    report: Dict[str, Dict[str, Any]] = {}
    for name in sorted(by_split):
        if name == train:
            continue
        held = sorted(by_split[name])
        ph = np.array([items[i].phash for i in held], dtype=np.uint64)
        dist = _min_distance(ph, tr_ph)
        md5_hit = [items[i].md5 in tr_md5 for i in held]
        stem_hit = [items[i].stem in rf_stems and items[i].stem in tr_stems for i in held]
        near_hit = (dist <= cfg.phash_threshold).tolist()
        mirror_hit = [False] * len(held)
        if cfg.mirror_aware and tr:
            for a, b, _ in near_pairs(ph, tr_phm, cfg.phash_threshold):
                if not mirror_hit[a] and float(items[held[a]].thumb @ tr_flip[b]) >= cfg.ncc_min:
                    mirror_hit[a] = True
        flags = [
            md5_hit[k] or near_hit[k] or mirror_hit[k] or (cfg.link_stems and stem_hit[k])
            for k in range(len(held))
        ]
        n_any = int(sum(flags))
        report[name] = {
            "n": len(held),
            "md5": int(sum(md5_hit)),
            "stem": int(sum(stem_hit)),
            "phash_le_t": int(sum(near_hit)),
            "mirror_confirmed": int(sum(mirror_hit)),
            "any": n_any,
            "pct": round(100.0 * n_any / len(held), 3) if held else 0.0,
            "phash_le_t_plus_2": int((dist <= cfg.phash_threshold + 2).sum()),
        }
    return report


def find_label_conflicts(
    items: Sequence[Item], grouping: Grouping, label_of: Callable[[int], Any]
) -> List[Dict[str, Any]]:
    """Same-photo components whose members carry different labels.

    ``label_of(index)`` returns a hashable label (HCT: the class id). Every component with
    more than one distinct label is reported as ``{"photo_id", "members", "labels"}`` with
    members sorted by key.
    """
    comps: Dict[int, List[int]] = defaultdict(list)
    for i in range(len(items)):
        comps[grouping.photo_of[i]].append(i)
    conflicts = []
    for pid in sorted(comps):
        members = sorted(comps[pid], key=lambda i: items[i].sort_key)
        labels = {label_of(i) for i in members}
        if len(labels) > 1:
            conflicts.append(
                {"photo_id": pid, "members": members, "labels": sorted(labels, key=repr)}
            )
    return conflicts


# --------------------------------------------------------------------------------------
# YOLO label lines
# --------------------------------------------------------------------------------------

Box = Tuple[int, float, float, float, float]


def _class_id(token: str) -> int:
    value = float(token)
    if not value.is_integer() or value < 0:
        raise ValueError(token)
    return int(value)


def yolo_line_to_box(tokens: Sequence[str]) -> Optional[Box]:
    """Convert the tokens of one label line into ``(class, cx, cy, w, h)``.

    * 5 tokens: a box, as is.
    * 7 or more tokens, odd count (class + even number of coordinates): a polygon, converted to
      its min/max box with coordinates clipped to [0, 1].
    * anything else (or non-numeric): ``None`` (malformed).

    Zero-area boxes are returned as they are; ``normalize_label_lines`` drops and counts them.
    """
    n = len(tokens)
    try:
        if n == 5:
            cls = _class_id(tokens[0])
            cx, cy, w, h = (float(t) for t in tokens[1:])
        elif n >= 7 and n % 2 == 1:
            cls = _class_id(tokens[0])
            coords = [min(1.0, max(0.0, float(t))) for t in tokens[1:]]
            xs, ys = coords[0::2], coords[1::2]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            w, h = max(xs) - min(xs), max(ys) - min(ys)
        else:
            return None
    except ValueError:
        return None
    if not all(np.isfinite(v) for v in (cx, cy, w, h)):
        return None
    return cls, cx, cy, w, h


def normalize_label_lines(lines: Iterable[str]) -> Tuple[List[Box], Dict[str, int]]:
    """Parse the lines of one label file into boxes.

    Returns ``(boxes, stats)`` with ``stats = {box, polygon_converted, malformed, zero_area,
    mixed_file}``; ``mixed_file`` is 1 when the file holds both boxes and polygons (such a
    file is silently misparsed by ultralytics, which then reads every line as a segment).
    """
    stats = {"box": 0, "polygon_converted": 0, "malformed": 0, "zero_area": 0, "mixed_file": 0}
    boxes: List[Box] = []
    seen_box = seen_poly = False
    for line in lines:
        tokens = line.split()
        if not tokens:
            continue
        box = yolo_line_to_box(tokens)
        if box is None:
            stats["malformed"] += 1
            continue
        is_poly = len(tokens) != 5
        if box[3] <= 0 or box[4] <= 0:
            stats["zero_area"] += 1
            continue
        if is_poly:
            stats["polygon_converted"] += 1
            seen_poly = True
        else:
            stats["box"] += 1
            seen_box = True
        boxes.append(box)
    stats["mixed_file"] = int(seen_box and seen_poly)
    return boxes, stats


def _fmt(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def format_yolo_box(box: Box) -> str:
    cls, cx, cy, w, h = box
    return f"{cls} {_fmt(cx)} {_fmt(cy)} {_fmt(w)} {_fmt(h)}"


# --------------------------------------------------------------------------------------
# Output directory guard and small writers
# --------------------------------------------------------------------------------------

REPORT_MARKER = "integrity_report.json"
GENERATED_PATHS = (
    "train",
    "valid",
    "val",
    "test",
    "splits",
    "data.yaml",
    "manifest.csv",
    "conflicts.csv",
    REPORT_MARKER,
)


def check_output_dir(
    output_dir: str, input_dirs: Iterable[str], overwrite: bool = False
) -> None:
    """Refuse unsafe output directories; with ``overwrite`` clear only generated paths.

    * the output may not equal, contain or sit inside any input directory;
    * a non-empty output is refused unless ``overwrite`` is set AND a previous
      ``integrity_report.json`` proves that this tool generated it;
    * ``overwrite`` removes only ``GENERATED_PATHS`` and leaves any other file alone.

    Raises ``ValueError`` with an actionable message.
    """
    out = os.path.realpath(output_dir)
    for inp in input_dirs:
        real = os.path.realpath(inp)
        if out == real or out.startswith(real + os.sep) or real.startswith(out + os.sep):
            raise ValueError(f"output dir {output_dir!r} overlaps input dir {inp!r}")
    if not os.path.exists(out) or not os.listdir(out):
        return
    if not overwrite:
        raise ValueError(
            f"output dir {output_dir!r} is not empty; choose a new directory or pass --overwrite"
        )
    if not os.path.isfile(os.path.join(out, REPORT_MARKER)):
        raise ValueError(
            f"refusing --overwrite on {output_dir!r}: no {REPORT_MARKER} from a previous run, "
            "so it was not generated by this tool"
        )
    for name in GENERATED_PATHS:
        target = os.path.join(out, name)
        if os.path.isdir(target) and not os.path.islink(target):
            shutil.rmtree(target)
        elif os.path.lexists(target):
            os.remove(target)


def write_csv(path: str, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    """Write a CSV with ``\\n`` line endings (byte-identical across runs and platforms)."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
