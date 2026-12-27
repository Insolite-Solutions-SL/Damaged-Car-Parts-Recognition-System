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
* ``build_groups``: union-find over exact, near-identical (mirror aware), Roboflow-stem and ORB
  keypoint links (crops, watermarks, recolours). It yields leakage-free "groups" (the unit that
  must never be split) and a cross-source deduplication decision. The ORB links only GROUP images;
  they never drop one.
* ``assign_splits``: deterministic, seeded, group-aware split (``resplit``, optionally stratified
  by class) or "train wins" (``preserve``).
* ``leakage_report``: recomputes train/held-out leakage independently of the grouping.
* ``find_label_conflicts``: the same photo carrying different labels.
* ``normalize_label_lines``: YOLO label cleanup (polygons and mixed files become 5-token boxes).
* ``discover_yolo_layout``: finds the images of a YOLO dataset in the usual layouts.
* ``check_output_dir``: guards against writing into (or over) the wrong directory.

The ORB stage needs OpenCV (an ultralytics dependency); it is imported lazily.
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

__version__ = "1.2.0"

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
    # ORB keypoint link: groups crops / watermarked / recoloured / mirrored copies (never drops)
    orb_link: bool = True
    orb_features: int = 300  # keypoints per image
    orb_size: int = 384  # long side (px) of the frame the keypoints are detected on
    orb_min_votes: int = 8  # shared keypoint-hash keys needed to verify a candidate pair
    orb_top_k: int = 6  # max candidate partners verified per image
    orb_min_inliers: int = 12  # RANSAC homography inliers to call two images the same photo
    orb_min_coverage: float = 0.02  # min fraction of a frame spanned by the inliers
    orb_rel_strength: float = 0.6  # a link must reach this fraction of the weaker endpoint's best link
    # families: ``(source | "*", regex, name)``; every file of a source whose name matches belongs to
    # ONE group (fixed cameras, template families, video frames). A regex may hold a named group
    # ``(?P<family>...)``: files then share a group per distinct value of it. Never drops a file.
    family_rules: Tuple[Tuple[str, str, str], ...] = ()
    # groups with more kept images than this never straddle splits: resplit puts them whole in the
    # first split (train) and the report lists them
    max_group_size: int = 500

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["ratios"] = list(self.ratios)
        d["family_rules"] = [list(rule) for rule in self.family_rules]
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
# ORB link stage (crops, watermarks, recolours, mirrored crops)
# --------------------------------------------------------------------------------------

_ORB_TABLES = 10      # hash tables of the keypoint index
_ORB_RUN_CAP = 12     # keys shared by more images than this are stop words (flat sky, borders...)
_ORB_RATIO = 0.75     # Lowe ratio test
_ORB_SEED = 0xC0FFEE  # fixes the (random) byte positions of the hash tables


def _require_cv2():
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "the ORB link stage needs OpenCV (an ultralytics dependency): install opencv-python "
            "or disable the stage (IntegrityConfig(orb_link=False) / --no-orb-link)"
        ) from exc
    return cv2


def orb_describe(args: Tuple[str, int, int]) -> Optional[Tuple[Any, ...]]:
    """ORB keypoints of one image and of its horizontal mirror. Top level for multiprocessing.

    Returns ``(width, height, desc, points, desc_mirror, points_mirror)`` of the downscaled
    grayscale frame (``size`` px on the long side), or ``None`` if the file cannot be read.
    """
    path, size, nfeatures = args
    cv2 = _require_cv2()
    cv2.setNumThreads(0)
    try:
        with Image.open(path) as im:
            im.draft("L", (size, size))  # fast, reduced-size JPEG decode
            gray = im.convert("L")
            w0, h0 = gray.size
            scale = float(size) / max(w0, h0)
            if scale < 1.0:
                gray = gray.resize((max(8, round(w0 * scale)), max(8, round(h0 * scale))), _LANCZOS)
        frame = np.asarray(gray, dtype=np.uint8)
    except Exception:  # noqa: BLE001 - unreadable file
        return None
    orb = cv2.ORB_create(nfeatures=nfeatures)
    parts: List[Any] = []
    for img in (frame, np.ascontiguousarray(frame[:, ::-1])):
        kps, des = orb.detectAndCompute(img, None)
        if des is None or not len(kps):
            parts += [np.zeros((0, 32), np.uint8), np.zeros((0, 2), np.float32)]
        else:
            parts += [des, np.array([k.pt for k in kps], dtype=np.float32)]
    return (frame.shape[1], frame.shape[0], *parts)


def _code_dtype(n: int):
    """Smallest unsigned type that holds a pair code ``lo * n + hi`` (halves the memory of the votes)."""
    return np.uint32 if n * n < 2 ** 32 else np.int64


def _table_pairs(keys: np.ndarray, owner: np.ndarray, n: int):
    """Pairs of different images that share a key in one table: (direct, mirror) pair codes.

    ``owner`` encodes ``image * 2 + mirrored`` (int32), so one array carries both.
    """
    dtype = _code_dtype(n)
    order = np.argsort(keys, kind="stable")
    ks, ow = keys[order], owner[order]
    del order
    empty = np.zeros(0, dtype)
    if len(ks) < 2:
        return empty, empty
    change = np.empty(len(ks), dtype=bool)
    change[0] = True
    change[1:] = ks[1:] != ks[:-1]
    starts = np.nonzero(change)[0]
    del change
    lengths = np.diff(np.append(starts, len(ks)))
    run_id = np.repeat(np.arange(len(starts), dtype=np.int32), lengths)
    run_len = lengths[run_id]
    pos = np.nonzero((run_len >= 2) & (run_len <= _ORB_RUN_CAP))[0]
    del run_len, lengths, starts
    direct: List[np.ndarray] = []
    mirror: List[np.ndarray] = []
    for step in range(1, _ORB_RUN_CAP):
        pos = pos[pos + step < len(ks)]
        pos = pos[run_id[pos] == run_id[pos + step]]
        if not len(pos):
            break
        a, b = ow[pos], ow[pos + step]
        img_a, img_b = (a >> 1).astype(np.int64), (b >> 1).astype(np.int64)
        code = (np.minimum(img_a, img_b) * n + np.maximum(img_a, img_b)).astype(dtype)
        other_image = img_a != img_b
        flipped = ((a ^ b) & 1) == 1
        direct.append(code[other_image & ~flipped])
        mirror.append(code[other_image & flipped])
    return (np.concatenate(direct) if direct else empty), (np.concatenate(mirror) if mirror else empty)


def _sorted_counts(parts: List[np.ndarray], dtype):
    """``(unique codes, counts)`` of the concatenation of ``parts`` (freed as it goes)."""
    parts = [p for p in parts if len(p)]
    if not parts:
        return np.zeros(0, dtype), np.zeros(0, np.int32)
    codes = np.concatenate(parts)
    parts.clear()
    codes.sort()
    change = np.empty(len(codes), dtype=bool)
    change[0] = True
    np.not_equal(codes[1:], codes[:-1], out=change[1:])
    first = np.flatnonzero(change)
    del change
    counts = np.diff(np.append(first, len(codes))).astype(np.int32)
    unique = codes[first]
    return unique, counts


def _lookup(unique: np.ndarray, counts: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Counts of ``codes`` in a sorted ``(unique, counts)`` table (0 when absent)."""
    out = np.zeros(len(codes), np.int32)
    if len(unique):
        at = np.minimum(np.searchsorted(unique, codes), len(unique) - 1)
        hit = unique[at] == codes
        out[hit] = counts[at[hit]]
    return out


def _orb_candidates(descs, n, min_votes, top_k, is_linked):
    """Candidate pairs ``(i, j, mirrored, votes)`` by voting on shared keypoint-hash keys.

    Every descriptor (of the image and of its mirror) is hashed by ``_ORB_TABLES`` tables, each
    keyed on three fixed random bytes of the 256-bit descriptor. Two images that show the same
    content share many keys, whatever the crop. Only pairs with at least ``min_votes`` shared
    keys are kept, at most ``top_k`` per image, and pairs already in one group are skipped.
    Pair codes are stored as uint32 whenever ``n`` allows, which keeps the memory low.
    """
    rows = [(k, d) for k, d in enumerate(descs) if d is not None and len(d[2]) + len(d[4])]
    if not rows:
        return []
    dtype = _code_dtype(n)
    desc = np.concatenate([d[2] for _, d in rows] + [d[4] for _, d in rows])
    owner = np.concatenate(
        [np.full(len(d[2]), 2 * k, np.int32) for k, d in rows]
        + [np.full(len(d[4]), 2 * k + 1, np.int32) for k, d in rows]
    )
    rng = np.random.default_rng(_ORB_SEED)
    direct_parts: List[np.ndarray] = []
    mirror_parts: List[np.ndarray] = []
    for _ in range(_ORB_TABLES):
        cols = np.sort(rng.choice(32, 3, replace=False))
        keys = (
            (desc[:, cols[0]].astype(np.uint32) << 16)
            | (desc[:, cols[1]].astype(np.uint32) << 8)
            | desc[:, cols[2]].astype(np.uint32)
        )
        d_codes, m_codes = _table_pairs(keys, owner, n)
        del keys
        direct_parts.append(d_codes)
        mirror_parts.append(m_codes)
    del desc, owner
    ud, cd = _sorted_counts(direct_parts, dtype)
    um, cm = _sorted_counts(mirror_parts, dtype)
    # a pair that reaches min_votes in total has at least half of them on one side: look only at
    # those pairs and fetch the other side's count by binary search
    half = (min_votes + 1) // 2
    codes = np.union1d(ud[cd >= half], um[cm >= half])
    votes_d, votes_m = _lookup(ud, cd, codes), _lookup(um, cm, codes)
    del ud, cd, um, cm
    total = votes_d + votes_m
    sel = total >= min_votes
    codes, votes_d, votes_m, total = codes[sel], votes_d[sel], votes_m[sel], total[sel]
    used = np.zeros(n, np.int32)
    out = []
    for q in np.lexsort((codes, -total)).tolist():
        i, j = divmod(int(codes[q]), n)
        if used[i] >= top_k and used[j] >= top_k:
            continue
        if is_linked(i, j):
            continue
        used[i] += 1
        used[j] += 1
        out.append((i, j, bool(votes_m[q] > votes_d[q]), int(total[q])))
    return out


def _orb_verify(a: Tuple[Any, ...], b: Tuple[Any, ...], mirrored: bool, ransac_px: float) -> Tuple[int, float]:
    """RANSAC homography between the keypoints of two images: ``(inliers, coverage)``.

    ``mirrored`` matches the mirror of ``a`` against ``b``. Coverage is the largest fraction of
    either frame spanned by the inliers (a crop covers the whole small image).
    """
    cv2 = _require_cv2()
    wa, ha, da, pa, dfa, pfa = a
    wb, hb, db, pb, _, _ = b
    desc_a, pts_a = (dfa, pfa) if mirrored else (da, pa)
    if len(desc_a) < 6 or len(db) < 6:
        return 0, 0.0
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc_a, db, k=2)
    good = [m[0] for m in matches if len(m) == 2 and m[0].distance < _ORB_RATIO * m[1].distance]
    if len(good) < 6:
        return 0, 0.0
    src = np.float32([pts_a[m.queryIdx] for m in good])
    dst = np.float32([pb[m.trainIdx] for m in good])
    homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
    if homography is None or mask is None:
        return 0, 0.0
    inl = mask.ravel() == 1
    count = int(inl.sum())
    if count == 0:
        return 0, 0.0

    def span(pts: np.ndarray, w: int, h: int) -> float:
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        return float((hi[0] - lo[0]) * (hi[1] - lo[1]) / (w * h))

    return count, max(span(src[inl], wa, ha), span(dst[inl], wb, hb))


def _relative_strength_filter(
    links: Sequence[Tuple[int, int, int]], fraction: float
) -> List[Tuple[int, int, int]]:
    """Keep the links whose inliers reach ``fraction`` of the best link of their weaker endpoint.

    Photos of one scene (same camera, same car park) match each other on the static background
    with far fewer inliers than a photo matches its own augmentations. Without this filter those
    weak background links chain unrelated photos into one huge group.
    """
    if fraction <= 0:
        return list(links)
    best: Dict[int, int] = defaultdict(int)
    for i, j, inliers in links:
        best[i] = max(best[i], inliers)
        best[j] = max(best[j], inliers)
    return [link for link in links if link[2] >= fraction * min(best[link[0]], best[link[1]])]


def orb_link_pairs(
    paths: Sequence[str], is_linked: Callable[[int, int], bool], cfg: "IntegrityConfig", workers: int = 0
) -> Tuple[List[Tuple[int, int, int]], Dict[str, Any]]:
    """Pairs ``(i, j, inliers)`` of ``paths`` that show the same photo despite crops, watermarks
    or recolouring, strongest evidence first.

    CPU only (OpenCV ORB). The result is meant for GROUPING (keep both images in one split),
    never for dropping files. Deterministic for a given OpenCV build.
    """
    n = len(paths)
    stats: Dict[str, Any] = {"enabled": True, "images": n, "unreadable": 0, "candidates": 0, "linked": 0}
    if n < 2:
        return [], stats
    _require_cv2()
    jobs = [(p, cfg.orb_size, cfg.orb_features) for p in paths]
    if workers and workers > 1:
        with Pool(workers) as pool:
            res = pool.map(orb_describe, jobs, chunksize=16)
    else:
        res = [orb_describe(j) for j in jobs]
    stats["unreadable"] = sum(r is None for r in res)
    candidates = _orb_candidates(res, n, cfg.orb_min_votes, cfg.orb_top_k, is_linked)
    stats["candidates"] = len(candidates)
    ransac_px = max(2.0, 0.01 * cfg.orb_size)
    linked: List[Tuple[int, int, int]] = []
    for i, j, mirrored, _votes in candidates:
        inliers, coverage = _orb_verify(res[i], res[j], mirrored, ransac_px)
        if inliers >= cfg.orb_min_inliers and coverage >= cfg.orb_min_coverage:
            linked.append((i, j, inliers))
    stats["verified"] = len(linked)
    linked = _relative_strength_filter(linked, cfg.orb_rel_strength)
    linked.sort(key=lambda link: (-link[2], link[0], link[1]))
    stats["linked"] = len(linked)
    return linked, stats


# --------------------------------------------------------------------------------------
# Family rules
# --------------------------------------------------------------------------------------


def parse_family_rule(text: str, whole_source: Optional[str] = None) -> Tuple[str, str, str]:
    """Parse a ``--family`` argument into ``(source, regex, name)``.

    ``NAME=REGEX`` applies to every source; ``SOURCE:NAME=REGEX`` to one source. ``whole_source``
    overrides the source (used by ``--single-group-source``). Raises ``ValueError`` on an empty
    name or pattern or an invalid regex.
    """
    head, sep, pattern = text.partition("=")
    if not sep or not head.strip() or not pattern.strip():
        raise ValueError(f"invalid family rule {text!r}; expected NAME=REGEX or SOURCE:NAME=REGEX")
    source, colon, name = head.partition(":")
    if not colon:
        source, name = "*", head
    if whole_source:
        source = whole_source
    if not name.strip() or not source.strip():
        raise ValueError(f"invalid family rule {text!r}; empty source or name")
    try:
        re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"invalid family rule {text!r}: {exc}") from exc
    return source.strip(), pattern, name.strip()


def _compile_family_rules(rules: Sequence[Tuple[str, str, str]]):
    compiled = []
    for source, pattern, name in rules:
        try:
            compiled.append((source, re.compile(pattern, re.IGNORECASE), name))
        except re.error as exc:
            raise ValueError(f"invalid family rule ({source!r}, {pattern!r}, {name!r}): {exc}") from exc
    return compiled


def _family_of(item: "Item", compiled) -> Optional[str]:
    """Family key of an item (first matching rule wins) or ``None``."""
    base = os.path.basename(item.filename or item.path)
    for source, regex, name in compiled:
        if source != "*" and source != item.source:
            continue
        match = regex.match(base)
        if match:
            member = match.groupdict().get("family")
            return f"{item.source}:{name}" + (f":{member}" if member else "")
    return None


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


def build_groups(
    items: Sequence[Item], cfg: Optional[IntegrityConfig] = None, workers: int = 0
) -> Grouping:
    """Link, group and deduplicate ``items`` (all of them must be fingerprinted).

    ``workers`` > 1 parallelises the ORB keypoint extraction (see ``orb_link_pairs``).
    """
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
    mirror_confirmed = mirror_unconfirmed = 0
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
            else:  # like the direct case: an unconfirmed close hash still groups, never dedups
                mirror_unconfirmed += 1
                ufg.union(i, j)
    stats["phash_mirror_confirmed"] = mirror_confirmed
    stats["phash_mirror_unconfirmed"] = mirror_unconfirmed
    stats["cross_source_near_identical_links"] = cross_links

    # families: one group per fixed camera / template family / video
    compiled_rules = _compile_family_rules(cfg.family_rules)
    family_members: Dict[str, List[int]] = defaultdict(list)
    if compiled_rules:
        for r, x in enumerate(s):
            key = _family_of(x, compiled_rules)
            if key is not None:
                family_members[key].append(r)
    family_ranks: set = set()
    for key in sorted(family_members):
        members = family_members[key]
        if len(members) < 2:
            continue
        for r in members[1:]:
            ufg.union(members[0], r)
        family_ranks.update(members)
    stats["families"] = {k: len(v) for k, v in sorted(family_members.items()) if len(v) >= 2}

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

    # ORB keypoint links: GROUP crops / watermarked / recoloured copies, only among kept images
    # (family members are already one group per family and are not described again)
    stats["orb"] = {"enabled": False}
    if cfg.orb_link:
        kept_ranks = [r for r in range(n) if keep_rank[r] and r not in family_ranks]
        linked, stats["orb"] = orb_link_pairs(
            [s[r].path for r in kept_ranks],
            lambda a, b: ufg.find(kept_ranks[a]) == ufg.find(kept_ranks[b]),
            cfg,
            workers=workers,
        )
        applied = 0
        for a, b, _inliers in linked:  # strongest first; groups never lose a link to a size cap
            if ufg.find(kept_ranks[a]) != ufg.find(kept_ranks[b]):
                ufg.union(kept_ranks[a], kept_ranks[b])
                applied += 1
        stats["orb"]["applied"] = applied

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
    strata: Optional[Callable[[int], Any]] = None,
    max_group_size: Optional[int] = None,
) -> Dict[int, str]:
    """Map every kept item index to a split name. A group never straddles splits.

    * ``resplit``: groups (ordered by their smallest member key, then shuffled with
      ``random.Random(seed)``) go greedily to the split with the largest remaining deficit.
      With ``strata`` (``item index -> label``, e.g. the class) each group takes the label of
      the majority of its members and every stratum is split on its own, so all strata keep
      the requested ratios.
    * ``preserve``: "train wins": the group goes to the earliest of ``names`` that any member
      came from in its source (``strata`` is ignored).
    * ``max_group_size``: in ``resplit``, a group with more images than this is not split and is
      not left to chance: it goes whole to ``names[0]`` (train). ``oversize_report`` lists them.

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

    by_stratum: Dict[Any, List[List[int]]] = defaultdict(list)
    for g in ordered:
        if strata is None:
            label: Any = None
        else:  # majority label of the group; ties broken by the label itself
            counts = Counter(strata(i) for i in g)
            label = sorted(counts, key=lambda lab: (-counts[lab], repr(lab)))[0]
        by_stratum[label].append(g)
    for label in sorted(by_stratum, key=repr):
        glist = by_stratum[label]
        total = sum(len(g) for g in glist)
        filled = [0] * len(names)
        if max_group_size:
            for g in [g for g in glist if len(g) > max_group_size]:
                for i in g:
                    split_of[i] = names[0]
                filled[0] += len(g)
            glist = [g for g in glist if len(g) <= max_group_size]
        random.Random(seed).shuffle(glist)
        for g in glist:
            deficits = [fractions[k] * total - filled[k] for k in range(len(names))]
            k = max(range(len(names)), key=lambda q: (deficits[q], -q))
            filled[k] += len(g)
            for i in g:
                split_of[i] = names[k]
    return split_of


def oversize_report(
    items: Sequence[Item], grouping: Grouping, max_group_size: Optional[int]
) -> Dict[str, Any]:
    """Groups of kept images larger than ``max_group_size`` (they go whole to train in ``resplit``)."""
    sizes = Counter(grouping.group_of[i] for i in range(len(items)) if grouping.keep[i])
    big = sorted((v for v in sizes.values() if max_group_size and v > max_group_size), reverse=True)
    return {"threshold": max_group_size, "groups": len(big), "images": sum(big), "largest": big[:10]}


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
    items: Sequence[Item],
    grouping: Grouping,
    label_of: Callable[[int], Any],
    level: str = "photo",
    only_kept: bool = False,
) -> List[Dict[str, Any]]:
    """Same-photo components whose members carry different labels.

    ``label_of(index)`` returns a hashable label (HCT: the class id). Every component with
    more than one distinct label is reported as ``{"photo_id", "members", "labels"}`` with
    members sorted by key. ``level="group"`` checks the (wider) split groups instead of the
    same-photo components: ORB, family and unconfirmed-hash links can join the same photo (or a
    near copy) carrying two labels. ``only_kept`` ignores items already dropped.
    """
    if level not in ("photo", "group"):
        raise ValueError(f"level must be 'photo' or 'group', got {level!r}")
    ids = grouping.photo_of if level == "photo" else grouping.group_of
    comps: Dict[int, List[int]] = defaultdict(list)
    for i in range(len(items)):
        if only_kept and not grouping.keep[i]:
            continue
        comps[ids[i]].append(i)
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
# YOLO dataset layouts
# --------------------------------------------------------------------------------------

_SPLIT_ALIASES = {
    "train": ("train",),
    "valid": ("valid", "val", "validation"),
    "val": ("val", "valid", "validation"),
    "test": ("test",),
}


@dataclass
class YoloLayout:
    """Images of one YOLO dataset: ``entries`` are ``(split, image_path, label_path | None)``."""

    layout: str  # "standard" | "inverted" | "flat" | "none"
    entries: List[Tuple[str, str, Optional[str]]]
    unrecognized: List[str]  # sub-directories that look like splits but were not used


def _list_images(directory: str) -> List[str]:
    return sorted(f for f in os.listdir(directory) if f.lower().endswith(IMAGE_EXTENSIONS))


def _alias_dirs(base: str, split: str, tail: Tuple[str, ...], head: Tuple[str, ...] = ()) -> List[str]:
    found = []
    for alias in _SPLIT_ALIASES.get(split, (split,)):
        path = os.path.join(base, *head, alias, *tail)
        if os.path.isdir(path):
            found.append(path)
    return found


def discover_yolo_layout(
    source_dir: str, splits: Sequence[str] = ("train", "valid", "test")
) -> YoloLayout:
    """Find the images of a YOLO dataset, whatever the layout.

    * ``standard``: ``<split>/images`` + ``<split>/labels`` (``val`` / ``validation`` count as
      ``valid``);
    * ``inverted``: ``images/<split>`` + ``labels/<split>``;
    * ``flat``: ``images/`` + ``labels/`` with no split folders (the annotation tool export);
      every image is reported in the first split (re-split it with ``resplit``).

    The first layout that yields images wins. ``layout == "none"`` (no entries) means the
    directory holds nothing recognisable: callers must treat that as an error.
    """
    entries: List[Tuple[str, str, Optional[str]]] = []

    def collect(split: str, img_dir: str, lbl_dir: str) -> None:
        for name in _list_images(img_dir):
            label = os.path.join(lbl_dir, os.path.splitext(name)[0] + ".txt")
            entries.append((split, os.path.join(img_dir, name), label if os.path.isfile(label) else None))

    for layout in ("standard", "inverted"):
        for split in splits:
            if layout == "standard":
                imgs = _alias_dirs(source_dir, split, ("images",))
            else:
                imgs = _alias_dirs(source_dir, split, (), head=("images",))
            if len(imgs) > 1:
                raise ValueError(f"{source_dir}: ambiguous split folders for {split!r}: {imgs}")
            if imgs:
                if layout == "standard":
                    lbl_dir = os.path.join(os.path.dirname(imgs[0]), "labels")
                else:
                    lbl_dir = os.path.join(source_dir, "labels", os.path.basename(imgs[0]))
                collect(split, imgs[0], lbl_dir)
        if entries:
            return YoloLayout(layout, entries, _unused_image_dirs(source_dir, entries))
    flat = os.path.join(source_dir, "images")
    if os.path.isdir(flat):
        collect(splits[0], flat, os.path.join(source_dir, "labels"))
        if entries:
            return YoloLayout("flat", entries, [])
    return YoloLayout("none", [], _unused_image_dirs(source_dir, []))


def _unused_image_dirs(source_dir: str, entries: Sequence[Tuple[str, str, Optional[str]]]) -> List[str]:
    """Image folders of ``source_dir`` (``x/images`` or ``images/x``) that no entry came from."""
    used = {os.path.dirname(e[1]) for e in entries}
    candidates: List[str] = []
    for name in sorted(os.listdir(source_dir)):
        path = os.path.join(source_dir, name)
        if not os.path.isdir(path):
            continue
        candidates.append(os.path.join(path, "images"))
        if name == "images":
            candidates += [os.path.join(path, sub) for sub in sorted(os.listdir(path))]
    return [
        os.path.relpath(c, source_dir)
        for c in candidates
        if os.path.isdir(c) and c not in used and _list_images(c)
    ]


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
