"""Canonical row checks, atomic output, and the training split."""
import json
from pathlib import Path
import tempfile

import numpy as np

from .contracts import CONTRACTS, PILOT_VIDEOS, TRAIN_ROWS
from .decode import LENGTH, SIDE, WINDOWS, read_archive, read_videos
from .sources import (KONVID, REVISION, archive_name, canonical, digest,
                      file_hash, local_selection, require)


def training_indices(rows):
    """Return the ordered 444 indices into the complete DAVIS training pool."""
    require(canonical(rows) == CONTRACTS["DAVIS-train"].rows, "Expected complete training pool")
    indices = [i for i, row in enumerate(rows) if row["video"] not in PILOT_VIDEOS]
    chosen = [rows[i] for i in indices]
    require(len(indices) == 444 and len({r["video"] for r in chosen}) == 74
            and canonical(chosen) == TRAIN_ROWS, "Unexpected training split")
    return indices


def check_rows(rows, spec):
    require(len(rows) == spec.sequences * WINDOWS, "Row count differs")
    require(canonical(rows) == spec.rows,
            "Row digest mismatch. Check source order, native decoders and frame metadata.")


def check_clips(array, rows):
    require(array.shape == (len(rows), LENGTH, SIDE, SIDE, 3) and array.dtype == np.uint8,
            "Expected five-frame uint8 RGB windows")
    for i, (clip, row) in enumerate(zip(array, rows)):
        require(digest(clip.tobytes()) == row["clip"], f"Pixel mismatch in window {i}")


def _read(directory, spec, strict_npz):
    archive, meta = directory / "patches.npz", directory / "manifest.json"
    require(not any(p.is_symlink() for p in (directory, archive, meta)), "Expected regular bundle")
    doc = json.loads(meta.read_bytes())
    rows = doc["rows"]
    check_rows(rows, spec)
    require(doc["shape"] == [len(rows), LENGTH, SIDE, SIDE, 3] and doc["layout"] == "NTHWC"
            and doc["dtype"] == "uint8" and doc["channels"] == "RGB", "Incorrect layout")
    if spec.subtree:
        require(doc["source_sha256"] == spec.source and doc["source_bytes"] == spec.size
                and doc["subtree"] == spec.subtree, "Incorrect image source")
    else:
        require(doc["revision"] == REVISION and doc["mp4_bytes"] == spec.size,
                "Incorrect MP4 revision")
        if "selection_sha256" in doc:
            require(doc["selection_sha256"] == spec.source, "Incorrect selection digest")
    sha = file_hash(archive)
    require(sha == doc["sha256"], "Compressed file differs from local manifest")
    if strict_npz:
        require(sha == spec.compressed, "Compressed bytes differ from reference")
    with np.load(archive, allow_pickle=False) as payload:
        require(payload.files == ["clips"], "Unexpected array members")
        clips = payload["clips"]
    check_clips(clips, rows)
    return clips, rows


def load(root, name, *, strict_npz=False):
    """Load (<uint8 NTHWC>, rows) after checking the fixed ordered row and pixel hashes."""
    return _read(Path(root) / name, CONTRACTS[name], strict_npz)


def save(directory, clips, rows, spec, strict_npz=False):
    """Publish a complete collection by renaming a fully verified local directory."""
    require(not directory.exists() and not directory.is_symlink(), "Choose a new destination")
    check_rows(rows, spec)
    check_clips(clips, rows)
    meta = dict(rows=rows, shape=list(clips.shape), dtype="uint8", layout="NTHWC", channels="RGB",
                numpy=np.__version__, rows_sha256=spec.rows,
                sampling="lexical video order, np.linspace(0,n-5,6,dtype=int)",
                crop_format="native pixels, x y width height, floor left and top",
                clip_format="SHA256 of cropped THWC RGB bytes in C order")
    if spec.subtree:
        import PIL
        meta.update(source=archive_name(directory.name), source_sha256=spec.source,
                    source_bytes=spec.size, subtree=spec.subtree, pillow=PIL.__version__,
                    hashes_format="SHA256 of original encoded frame bytes")
    else:
        import cv2
        meta.update(source="KoNViD-1k", revision=REVISION, mp4_bytes=spec.size,
                    selection_sha256=spec.source, opencv=cv2.__version__, decoder="OpenCV CAP_FFMPEG",
                    hashes_format="SHA256 of full decoded RGB frames in C order")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        archive = stage / "patches.npz"
        np.savez_compressed(archive, clips=clips)
        meta["sha256"] = file_hash(archive)
        meta["compressed_reference_match"] = meta["sha256"] == spec.compressed
        (stage / "manifest.json").write_bytes((json.dumps(meta, indent=2) + "\n").encode("utf8"))
        _read(stage, spec, strict_npz)
        require(not directory.exists(), "Destination already exists")
        stage.rename(directory)
    return meta


def prepare(source, root, name, *, strict_npz=False):
    """Prepare one collection without relying on a network connection."""
    directory = Path(root) / name
    spec = CONTRACTS[name]
    if directory.exists():
        load(root, name, strict_npz=strict_npz)
        return json.loads((directory / "manifest.json").read_bytes())
    source = Path(source)
    if name == KONVID:
        folder = source / "konvid"
        clips, rows = read_videos(folder, local_selection(folder))
    else:
        clips, rows = read_archive(source / archive_name(name), spec)
    if name == "DAVIS-train":
        training_indices(rows)
    return save(directory, clips, rows, spec, strict_npz)


def check_disjoint(collections):
    """Check exact overlaps across collections while allowing repeated frames within a video."""
    clips, frames = set(), set()
    for name, rows in collections.items():
        seen = {row["clip"] for row in rows}
        require(clips.isdisjoint(seen), f"Identical window shared with {name}")
        clips.update(seen)
        # Image archives hash original files. MP4s hash full decoded RGB frames.
        if name != KONVID:
            seen = {h for row in rows for h in row["hashes"]}
            require(frames.isdisjoint(seen), f"Identical frame file shared with {name}")
            frames.update(seen)
