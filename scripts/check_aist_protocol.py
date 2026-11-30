"""Asset-free tests for camera/pose separation in AIST++ experiments."""
import json
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.aist_dataset import AISTDataset
from scripts.run_aist_experiments import CAMERAS, EVAL_CAMERAS, METHODS, make_config


class ProtocolChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        motion = self.root / "motion.pkl"
        with motion.open("wb") as stream:
            pickle.dump({"smpl_poses": np.zeros((120, 72)), "smpl_trans": np.zeros((120, 3)),
                         "smpl_scaling": np.ones(1)}, stream)
        (self.root / "metadata.json").write_text(json.dumps({"sequence": "fixture",
            "sample_indices": list(range(120)), "motion_file": str(motion)}))
        cameras = [{"name": f"c{i:02d}", "matrix": np.eye(3).tolist(), "size": [4, 4],
                    "rotation": [0., 0., 0.], "translation": [0., 0., 0.]} for i in range(1, 10)]
        self.camera_file = self.root / "cameras.json"
        self.camera_file.write_text(json.dumps(cameras))
        reader = patch("datasets.aist_dataset.cv2.imread", side_effect=lambda path, *args:
                       np.ones((4, 4) if str(path).endswith(".png") else (4, 4, 3), dtype=np.uint8) * 255)
        reader.start()
        self.addCleanup(reader.stop)

    def dataset(self, count, **kwargs):
        return AISTDataset(self.root, self.camera_file, train_cameras=CAMERAS[count],
                           sample_all_cameras=True, eval_cameras=EVAL_CAMERAS, **kwargs)

    def test_exhaustive_training_pairs_and_embedding_count(self):
        for count in (3, 6):
            dataset = self.dataset(count)
            self.assertEqual(dataset.n_frames(), 100)
            self.assertEqual(len(dataset), 100 * count)
            pairs = {(sample["_index"]["order_frame_idx"], sample["camera_ids"][0])
                     for sample in (dataset[i] for i in range(len(dataset)))}
            expected = {(frame, camera) for frame in range(100) for camera in CAMERAS[count]}
            self.assertEqual(pairs, expected)
            self.assertEqual(dataset[0]["camera_ids"], dataset[0]["camera_ids"])

    def test_identical_heldout_pairs_for_both_camera_counts(self):
        for count in (3, 6):
            dataset = self.dataset(count, eval=True)
            self.assertEqual(len(dataset), 60)
            pairs = {(sample["_index"]["order_frame_idx"], sample["camera_ids"][0])
                     for sample in (dataset[i] for i in range(len(dataset)))}
            self.assertEqual(pairs, {(frame, camera) for frame in range(100, 120) for camera in EVAL_CAMERAS})
            self.assertFalse(set(CAMERAS[count]) & set(EVAL_CAMERAS))

    def test_configs_differ_only_in_features_and_camera_budget(self):
        for method in METHODS:
            config = make_config(method, 3, 17, self.root)
            self.assertEqual(config.train.warmup_steps, 0)
            self.assertEqual(config.train.iterations, 5000)
            self.assertEqual(config.cor_gs.enabled, method in ("corgs", "combined"))
            self.assertEqual(config.train.fsgs.enabled, method in ("fsgs", "combined"))
            self.assertEqual(config.train.depth_weight > 0, method in ("depth", "combined"))
            if method not in ("depth", "combined"):
                self.assertIsNone(config.data.depth_root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
