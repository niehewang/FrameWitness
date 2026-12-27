"""Read selected frame images or decode MP4s into ordered RGB windows."""
from collections import defaultdict
from io import BytesIO
from pathlib import PurePosixPath
import re
import tarfile

import numpy as np

from .sources import digest, require, validate

WINDOWS, LENGTH, SIDE = 6, 5, 192


def allocate(sequences):
    return np.empty((sequences * WINDOWS, LENGTH, SIDE, SIDE, 3), dtype=np.uint8)


def schedule(video, names):
    """Track every use of a frame, including overlap between short windows."""
    n = len(names)
    require(n >= LENGTH, "Sequence shorter than one window")
    starts = np.linspace(0, n - LENGTH, WINDOWS, dtype=int).tolist()
    rows, destinations = [], defaultdict(list)
    for j, start in enumerate(starts):
        rows.append(dict(video=video, start=start, n_frames=n,
                         names=names[start:start + LENGTH], hashes=[None] * LENGTH))
        for t in range(LENGTH):
            destinations[start + t].append((j, t))
    return rows, destinations


def place(rgb, fingerprint, destinations, clips, rows):
    h, w, channels = rgb.shape
    require(channels == 3 and min(w, h) >= SIDE and rgb.dtype == np.uint8,
            "Expected native RGB with both dimensions at least 192")
    x, y = (w - SIDE) // 2, (h - SIDE) // 2
    for i, t in destinations:
        row = rows[i]
        row["crop"] = [x, y, SIDE, SIDE]
        row["source_wh"] = [w, h]
        row["hashes"][t] = fingerprint
        clips[i, t] = rgb[y:y + SIDE, x:x + SIDE]


def finish(clips, rows):
    require(len(clips) == len(rows), "Incomplete collection")
    dimensions = {}
    for row, clip in zip(rows, clips):
        require(None not in row["hashes"], "Missing decoded frame")
        require(dimensions.setdefault(row["video"], row["source_wh"]) == row["source_wh"],
                "Frame dimensions changed")
        row["clip"] = digest(clip.tobytes())
    return clips, rows


def frame_index(members, tree):
    """Resolve an exact ground-truth tree, without extracting anything to disk."""
    target = PurePosixPath(tree)
    files = defaultdict(dict)
    for member in members:
        p = PurePosixPath(member.name)
        require(not p.is_absolute() and ".." not in p.parts and "\\" not in member.name
                and ":" not in member.name and (member.isdir() or member.isfile()),
                "Unsafe archive member")
        if member.isdir() or not p.is_relative_to(target):
            continue
        if any(s.startswith(".") or s.casefold() in {"__macosx", "annotations"} for s in p.parts):
            continue
        if p.suffix.lower() not in {".jpeg", ".png", ".jpg"}:
            continue
        require(p.parent.parent == target, "Unexpected frame path depth")
        group = files[p.parent.name]
        require(p.name not in group, "Duplicate filename")
        group[p.name] = member
    require(files, "No matching frame sequences")
    for title in sorted(files):
        names = sorted(files[title])
        suffixes = [re.search(r"(\d+)$", PurePosixPath(f).stem) for f in names]
        if any(suffixes):
            indices = [int(z.group(1)) for z in suffixes if z]
            require(indices == list(range(indices[0], indices[0] + len(names))),
                    "Nonconsecutive source frames")
        yield title, [files[title][n] for n in names]


def images(archive, groups):
    """Use one forward pass through the selected tar members."""
    from PIL import Image
    clips, rows = allocate(len(groups)), []
    requested = []
    for title, frames in groups:
        local, targets = schedule(title, [f.name for f in frames])
        offset = len(rows)
        for i, places in targets.items():
            requested.append((frames[i], [(offset + j, t) for j, t in places]))
        rows.extend(local)
    shapes = {}
    for frame, destinations in sorted(requested, key=lambda pair: pair[0].offset_data):
        with archive.extractfile(frame) as stream:
            raw = stream.read()
        with Image.open(BytesIO(raw), formats=("JPEG", "PNG")) as image:
            title = rows[destinations[0][0]]["video"]
            require(shapes.setdefault(title, image.size) == image.size, "Changing image dimensions")
            rgb = np.asarray(image.convert("RGB"))
            place(rgb, digest(raw), destinations, clips, rows)
    return finish(clips, rows)


def read_archive(path, spec):
    validate(path, spec.size, spec.source)
    # Several archives carry the same suffix but are plain tar streams.
    with tarfile.open(path, mode="r:*") as archive:
        groups = list(frame_index(archive.getmembers(), spec.subtree))
        require(len(groups) == spec.sequences, "Unexpected number of sequences")
        return images(archive, groups)


def movie(video, frames, n, fps, source_hash):
    """Use sequential BGR decoding, including unselected instants, to detect truncation."""
    require(30 <= n <= 2000 and np.isfinite(fps) and fps > 0, "Invalid video timebase")
    names = [f"{video}.mp4#{t:05d}" for t in range(n)]
    rows, destinations = schedule(video, names)
    clips = allocate(1)
    shape, count = None, 0
    for i, bgr in enumerate(frames):
        require(i < n and bgr.ndim == 3 and bgr.shape[2] == 3 and bgr.dtype == np.uint8,
                "Unexpected decoded frame")
        require(shape is None or bgr.shape == shape, "Changing video dimensions")
        shape = bgr.shape
        count += 1
        if i in destinations:
            rgb = np.ascontiguousarray(bgr[..., ::-1])
            place(rgb, digest(rgb.tobytes()), destinations[i], clips, rows)
    require(count == n, "Decoded frame count differs from container")
    for row in rows:
        row.update(fps=fps, source_sha256=source_hash)
    return finish(clips, rows)


def read_movie(path, record):
    import cv2
    validate(path, record["size"], record["sha256"])
    decoder = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        require(decoder.isOpened(), "MP4 unavailable for decoding")
        n = int(decoder.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(decoder.get(cv2.CAP_PROP_FPS))

        def frames():
            while True:
                ok, frame = decoder.read()
                if not ok:
                    break
                yield frame

        return movie(path.stem, frames(), n, fps, record["sha256"])
    finally:
        decoder.release()


def read_videos(directory, records):
    import cv2
    cv2.setNumThreads(1)
    clips, rows = allocate(len(records)), []
    # Selection uses the ID hash. Downstream indexing uses lexical basenames.
    for i, entry in enumerate(sorted(records, key=lambda r: r["path"])):
        part, local = read_movie(directory / entry["path"], entry)
        clips[i * WINDOWS:(i + 1) * WINDOWS] = part
        rows.extend(local)
    return clips, rows
