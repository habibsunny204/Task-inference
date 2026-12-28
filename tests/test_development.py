"""Offline checks for a fresh source archive, without downloading TOC-UCO."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_reference
import build_annotation_packets as packets
import compile_annotations as annotations
import fetch_tocuco as toc
import score_preliminary
import score_reference as scorer
import verify_prompts


class Development(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)

    def test_frozen_files(self):
        # Check the distributed bytes before running any script that writes hashes.
        scorer.check_frozen()
        for path in (scorer.BENCH / "reference_labels.csv", scorer.BENCH / "reference_instances.csv",
                     scorer.SYS / "rules/predictions.csv"):
            self.assertNotIn(b"\r", path.read_bytes())

    def test_preliminary_rmse(self):
        n, counts, means = score_preliminary.score()
        self.assertEqual((n, counts), (59, {"autogluon": 11, "sklearn": 24}))
        self.assertEqual(len(means), 11)
        change = means.reset_index().set_index("candidate_id").increase_pct
        self.assertEqual((round(change.min(), 2), round(change.max(), 2)), (9.16, 44.07))
        self.assertEqual(round(change["openml_44993"], 2), 32.21)
        self.assertEqual(round(change["openml_45012"], 2), 41.26)

    def test_rebuilt_prompt_bytes(self):
        # One bundled OpenML table exercises both sample rows and documentation offline.
        row = pd.read_csv(packets.ROOT / "benchmark/pilot_shortlist.csv").set_index(
            "candidate_id", drop=False).loc["openml_29"]
        df, title, doc = packets.load(row)
        packets.write_packets(self.tmp, "I005", df, row.target_column, title, doc)
        for c in ("C0", "C1", "C2"):
            path = self.tmp / c / "I005.md"
            self.assertNotIn(b"\r", path.read_bytes())
            for lib, folder in verify_prompts.BUNDLES:
                base = Path(lib.__file__).parent
                digest = verify_prompts.prompt_hash(lib, base, path, c)
                for model in lib.load_bundle(base)[0]["models"]:
                    raw = packets.ROOT / "results/systems" / folder / lib.model_slug(model) / c / "I005.json"
                    self.assertEqual(digest, json.loads(raw.read_bytes())["prompt_sha256"])

    def test_rebuild_reference(self):
        shutil.copyfile(scorer.BENCH / "annotation_key.csv", self.tmp / "annotation_key.csv")
        shutil.copytree(build_reference.ADJ, self.tmp / "adjudication")
        with patch.object(build_reference, "ADJ", self.tmp / "adjudication"), \
                patch.object(build_reference, "BENCH", self.tmp), contextlib.redirect_stdout(io.StringIO()):
            build_reference.main()
        for name in ("reference_labels.csv", "reference_instances.csv", "reference_labels.sha256"):
            self.assertEqual((self.tmp / name).read_bytes(), (scorer.BENCH / name).read_bytes(), name)

    def test_changed_predictions_and_incomplete_manifest(self):
        shutil.copytree(scorer.SYS / "rules", self.tmp / "rules")
        with patch.object(scorer, "SYS", self.tmp):
            (self.tmp / "rules/predictions.csv").write_bytes(b"changed\n")
            with self.assertRaisesRegex(SystemExit, "predictions.csv changed"):
                scorer.check_frozen()
            (self.tmp / "rules/predictions.sha256").write_bytes(b"")
            with self.assertRaisesRegex(SystemExit, "manifest"):
                scorer.check_frozen()

    def test_missing_packets_stop_before_writing(self):
        packets = self.tmp / "packets"
        with patch.object(annotations, "PACKETS", packets):
            with self.assertRaisesRegex(SystemExit, r"168/168.*build_annotation_packets"):
                annotations.main(self.tmp)
            for iid in pd.read_csv(annotations.KEY).instance_id:
                for c in annotations.CONDITIONS:
                    (packets / c).mkdir(exist_ok=True, parents=True)
                    (packets / c / f"{iid}.md").write_bytes(b"packet")
            self.assertEqual(len(annotations.require_packets()), 168)
            (packets / "C1/I001.md").unlink()
            with self.assertRaisesRegex(SystemExit, r"1/168.*C1/I001.md"):
                annotations.main(self.tmp)
            self.assertFalse((self.tmp / "annotations_compiled.csv").exists())

    def test_tocuco_original_rename_and_known_updates(self):
        # Simulate the manifest's digests without redistributing any tables.
        original = pd.read_csv(toc.MANIFEST).set_index("path").sha256.to_dict()
        digests = {self.tmp / name: digest for name, digest in original.items()}
        for p in digests:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
        with patch.object(toc, "sha256", side_effect=digests.__getitem__), contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(toc.verify(self.tmp, strict=True))
            old, new = self.tmp / toc.ORIGINAL, self.tmp / toc.RENAMED
            old.rename(new)
            digests[new] = digests.pop(old)
            self.assertTrue(toc.verify(self.tmp, strict=True))
            digests.update({self.tmp / name: digest for name, digest in toc.UPDATED.items()})
            self.assertTrue(toc.verify(self.tmp))
            self.assertFalse(toc.verify(self.tmp, strict=True))
            digests[new] = "unexpected"
            self.assertFalse(toc.verify(self.tmp))
            digests[new] = original[toc.ORIGINAL]
            digests[self.tmp / "TOC-UCO/metadata.csv"] = "unexpected"
            self.assertFalse(toc.verify(self.tmp))
            (self.tmp / "TOC-UCO/metadata.csv").unlink()
            self.assertFalse(toc.verify(self.tmp))
