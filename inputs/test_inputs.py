"""Synthetic fixtures for the native-resolution video input pipeline."""
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from . import bundle, decode, sources
from .contracts import Contract, PILOT_VIDEOS


def sample_frame(i):
    y, x = np.indices((197, 201), dtype=np.uint8)
    return np.stack((x, y, np.full_like(y, i)), axis=-1)


def png(i):
    with BytesIO() as data:
        Image.fromarray(sample_frame(i)).save(data, format="PNG")
        return data.getvalue()


def make_archive(path, compressed=False):
    with tarfile.open(path, "w:gz" if compressed else "w:") as archive:
        for prefix in ("Vid4/LQ/z", "Vid4/GT/z", "Vid4/GT/a", "Vid4/GT/.hidden"):
            for i in reversed(range(8)):
                content = png(i + (10 if prefix.endswith("z") else 0))
                member = tarfile.TarInfo(f"{prefix}/{i:05d}.png")
                member.size = len(content)
                archive.addfile(member, BytesIO(content))
    return Contract(2, path.stat().st_size, sources.file_hash(path), "", "", "Vid4/GT")


class InputTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)

    def test_tar_variants_native_crop_and_short_sequence_overlap(self):
        first = None
        for compression in (False, True):
            path = self.folder / f"example-{compression}.tar.gz"
            spec = make_archive(path, compression)
            clips, rows = decode.read_archive(path, spec)
            self.assertEqual(clips.shape, (12, 5, 192, 192, 3))
            self.assertEqual([r["video"] for r in rows], ["a"] * 6 + ["z"] * 6)
            self.assertEqual([r["start"] for r in rows[:6]], [0, 0, 1, 1, 2, 3])
            for i, row in enumerate(rows):
                self.assertEqual(row["crop"], [4, 2, 192, 192])
                self.assertEqual(row["source_wh"], [201, 197])
                for j in range(5):
                    code = row["start"] + j + (10 if i >= 6 else 0)
                    np.testing.assert_array_equal(clips[i, j], sample_frame(code)[2:194, 4:196])
                    self.assertEqual(row["hashes"][j], sources.digest(png(code)))
            if first is not None:
                self.assertEqual(rows, first)
            first = rows

    def test_gap_duplicate_link_and_escape(self):
        def member(name):
            return tarfile.TarInfo("Vid4/GT/a/" + name)
        link = member("link")
        link.type = tarfile.SYMTYPE
        for group in ([member("1.png"), member("3.png")], [member("a.png")] * 2,
                      [link], [member("../../frame.png")], [tarfile.TarInfo("/invalid")]):
            with self.assertRaises(ValueError):
                list(decode.frame_index(group, "Vid4/GT"))

    def test_source_hash_failure_precedes_open(self):
        path = self.folder / "sample"
        spec = make_archive(path)
        with patch.object(tarfile, "open") as opener:
            with self.assertRaises(ValueError):
                decode.read_archive(path, replace(spec, source="0" * 64))
            opener.assert_not_called()

    def test_bgr_decode_cadence_and_full_frame_hash(self):
        source_hash = sources.digest(b"fixture")
        clips, rows = decode.movie("73", map(sample_frame, range(59)), 59, 25.0, source_hash)
        self.assertEqual([row["start"] for row in rows], [0, 10, 21, 32, 43, 54])
        for i, row in enumerate(rows):
            self.assertEqual(row["source_sha256"], source_hash)
            self.assertEqual(row["fps"], 25.0)
            for j in range(5):
                index = row["start"] + j
                rgb = sample_frame(index)[..., ::-1]
                self.assertEqual(row["names"][j], f"73.mp4#{index:05d}")
                self.assertEqual(row["hashes"][j], sources.digest(rgb.tobytes()))
                np.testing.assert_array_equal(clips[i, j], rgb[2:194, 4:196])

    def test_bad_video_metadata_and_shape(self):
        frame = sample_frame(1)
        for stream in ([frame] * 29, [frame] * 31, [frame, frame[:-1]], [frame[:150]],
                       [frame[:, :, 1]], [frame.astype(np.float32)]):
            with self.assertRaises(ValueError):
                decode.movie("73", stream, 30, 25.0, "fixture")

    def test_local_movie_order_and_input_hash(self):
        names = ["1.mp4", "4.mp4", "20.mp4"]
        records = []
        for name in names:
            content = name.encode("ascii")
            (self.folder / name).write_bytes(content)
            records.append(dict(path=name, size=len(content), sha256=sources.digest(content)))
        records.sort(key=sources.rank)
        self.assertEqual(sources.rank({"path": "1.mp4"})[0], sources.digest(b"1"))
        spec = Contract(3, sum(e["size"] for e in records), sources.canonical(records), "", "")
        with patch.dict(sources.CONTRACTS, {sources.KONVID: spec}):
            self.assertEqual(sources.local_selection(self.folder), records)
            (self.folder / names[0]).write_bytes(b"2.mp4")
            with self.assertRaises(ValueError):
                sources.local_selection(self.folder)
        with self.assertRaises(ValueError):
            sources.rank({"path": "../73.mp4"})

    def test_ordered_catalog_requires_full_inventory(self):
        records = [dict(path=f"{i}.mp4", size=1, sha256=sources.digest(str(i).encode()))
                   for i in range(1, 1201)]
        ranked = sorted(records, key=sources.rank)
        spec = Contract(128, 128, sources.canonical(ranked[:128]), "", "")
        with patch.object(sources, "CATALOG", sources.canonical(ranked)), \
                patch.dict(sources.CONTRACTS, {sources.KONVID: spec}):
            self.assertEqual(sources.select_catalog(records[::-1]), ranked[:128])
            with self.assertRaises(ValueError):
                sources.select_catalog(records[:-1])

    def test_split_preserves_indices_and_excludes_whole_videos(self):
        self.assertEqual(len(set(PILOT_VIDEOS)), 16)
        titles = sorted([*PILOT_VIDEOS, *(f"scene{i}" for i in range(74))])
        rows = [dict(video=name, start=i) for name in titles for i in range(6)]
        expected = [i for i, row in enumerate(rows) if row["video"].startswith("scene")]
        spec = Contract(90, 0, "", sources.canonical(rows), "")
        training = sources.canonical([rows[i] for i in expected])
        with patch.dict(bundle.CONTRACTS, {"DAVIS-train": spec}), \
                patch.object(bundle, "TRAIN_ROWS", training):
            self.assertEqual(bundle.training_indices(rows), expected)
            with self.assertRaises(ValueError):
                bundle.training_indices(rows[::-1])

    def test_integrity_after_reload_and_compression_variation(self):
        path = self.folder / "frames"
        spec = make_archive(path)
        clips, rows = decode.read_archive(path, spec)
        spec = replace(spec, rows=sources.canonical(rows), compressed="a" * 64)
        directory = self.folder / "Vid4"
        with self.assertRaises(ValueError):
            bundle.save(directory, clips, rows, spec, strict_npz=True)
        self.assertFalse(directory.exists())
        doc = bundle.save(directory, clips, rows, spec)
        self.assertFalse(doc["compressed_reference_match"])
        array, loaded = bundle._read(directory, spec, False)
        np.testing.assert_array_equal(array, clips)
        self.assertEqual(loaded, rows)
        with self.assertRaises(ValueError):
            bundle.save(directory, clips, rows, spec)
        array[0, 0, 0, 0, 0] ^= 1
        with self.assertRaises(ValueError):
            bundle.check_clips(array, loaded)
        doc["rows"].reverse()
        (directory / "manifest.json").write_text(json.dumps(doc), encoding="utf8")
        with self.assertRaises(ValueError):
            bundle._read(directory, spec, False)

    def test_different_titles_do_not_hide_reused_content(self):
        a = dict(video="one", hashes=["a"], clip="first")
        b = dict(video="two", hashes=["b"], clip="second")
        bundle.check_disjoint({"x": [a], "y": [b]})
        for c in (dict(b, clip="first"), dict(b, hashes=["a"])):
            with self.assertRaises(ValueError):
                bundle.check_disjoint({"x": [a], "y": [c]})


if __name__ == "__main__":
    unittest.main()
