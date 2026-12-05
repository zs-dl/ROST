"""Exercise the installed Python and command-line entry points."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy import sparse

from rost import ROST


def demo():
    rng = np.random.default_rng(456)
    scale = np.repeat([-2.0, 0.0, 2.0], 24)[:, None]
    views = [scale + rng.normal(0, 0.6, size=(72, width)) for width in (2, 4)]
    return views, np.asarray([f"sample-{index:03d}" for index in range(len(scale))])


class ROSTTest(unittest.TestCase):
    def test_api_preserves_input_order(self):
        views, ids = demo()
        model = ROST(n_clusters=3)
        labels = model.fit_predict(views, sample_ids=ids, view_names=["a", "b"])
        self.assertEqual(labels.shape, ids.shape)
        self.assertEqual(labels.dtype.kind, "i")
        self.assertEqual(len(np.unique(labels)), 3)
        self.assertIs(model.labels_, labels)
        self.assertEqual(model.diagnostics_["view_names"], ["a", "b"])
        permutation = np.random.default_rng(44).permutation(len(ids))
        reordered = model.fit_predict([view[permutation] for view in views], sample_ids=ids[permutation])
        np.testing.assert_array_equal(reordered, labels[permutation])

    def test_paper_variants_return_flat_partitions(self):
        views, ids = demo()
        for variant in ("initial", "without_receiver", "without_sign", "without_feedback"):
            with self.subTest(variant=variant):
                labels = ROST(n_clusters=3, variant=variant).fit_predict(views, sample_ids=ids)
                self.assertEqual(labels.shape, ids.shape)
                self.assertEqual(labels.dtype.kind, "i")

    def test_rejects_invalid_input(self):
        views, ids = demo()
        invalid = (
            ([views[0]], ids, None),
            ([views[0], views[1][:-1]], ids, None),
            ([views[0], views[1] * np.nan], ids, None),
            ([views[0], views[1].astype(complex)], ids, None),
            ([views[0], sparse.csr_array(views[1])], ids, None),
            (views, ["duplicate"] * len(ids), None),
            (views, list(range(len(ids))), None),
            (views, "sample", None),
            (views, ids, ["repeat", "repeat"]),
        )
        for matrices, sample_ids, names in invalid:
            with self.subTest(views_type=type(matrices), ids_type=type(sample_ids), names=names):
                with self.assertRaises(ValueError):
                    ROST(n_clusters=3).fit_predict(matrices, sample_ids=sample_ids, view_names=names)
        with self.assertRaises(ValueError):
            ROST(n_clusters=len(ids) + 1).fit_predict(views, sample_ids=ids)
        with self.assertRaises(ValueError):
            ROST(n_clusters=1)

    def test_cli_rejects_bad_archives_and_overwrite(self):
        views, ids = demo()
        with TemporaryDirectory() as directory:
            source = Path(directory) / "views.npz"
            output = Path(directory) / "labels.npz"
            command = [
                sys.executable, "-m", "rost", "--input", str(source), "--output", str(output), "--k", "3"
            ]
            for fields in (
                {"sample_ids": ids, "view_0": views[0], "view_2": views[1]},
                {"sample_ids": ids.astype(object), "view_0": views[0], "view_1": views[1]},
            ):
                np.savez(source, **fields)
                rejected = subprocess.run(command, text=True, capture_output=True)
                self.assertEqual(rejected.returncode, 2, rejected.stderr)
                self.assertFalse(output.exists())

            np.savez(source, sample_ids=ids, view_0=views[0], view_1=views[1])
            completed = subprocess.run(command, text=True, capture_output=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            with np.load(output, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["sample_ids"], ids)
                np.testing.assert_array_equal(data["labels"], ROST(3).fit_predict(views, sample_ids=ids))
            saved = output.read_bytes()
            rejected = subprocess.run(command, text=True, capture_output=True)
            self.assertEqual(rejected.returncode, 2, rejected.stderr)
            self.assertEqual(output.read_bytes(), saved)


if __name__ == "__main__":
    unittest.main()
