import tempfile
from pathlib import Path
import unittest

from dm_env import specs
import numpy as np
import torch

from tools.replay import ReplayBuffer, make_replay_loader


DATA_SPECS = [
    specs.Array((1,), np.float32, name) for name in ["action", "reward", "discount"]
]


def episode(length, marker):
    return {
        name: np.full((length, 1), marker, np.float32)
        for name in ["action", "reward", "discount"]
    }


class ReplayCapacityTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def buffer(self, **kwargs):
        return ReplayBuffer(
            DATA_SPECS,
            [],
            Path(self.directory.name),
            length=2,
            minlen=2,
            maxlen=2,
            device="cpu",
            save_episodes=False,
            **kwargs,
        )

    def test_default_zero_capacity_keeps_multiple_episodes(self):
        buffer = self.buffer()
        buffer.add_episode(episode(3, 1))
        buffer.add_episode(episode(4, 2))
        self.assertEqual(buffer.stats["loaded_steps"], 7)
        self.assertEqual(buffer.stats["loaded_episodes"], 2)
        self.assertEqual(len(buffer), 7)
        batch = next(iter(make_replay_loader(buffer, 2)))
        self.assertEqual(batch["action"].shape, (2, 2, 1))
        self.assertIsInstance(batch["action"], torch.Tensor)
        self.assertEqual(batch["action"].device.type, "cpu")

    def test_oversized_first_episode_remains_sampleable(self):
        buffer = self.buffer(capacity=3)
        buffer.add_episode(episode(5, 1))
        self.assertEqual(buffer.stats["loaded_steps"], 5)
        self.assertEqual(buffer.stats["loaded_episodes"], 1)
        batch = next(iter(make_replay_loader(buffer, 1)))
        self.assertTrue(torch.all(batch["action"] == 1))

    def test_oversized_new_episode_replaces_older_episodes(self):
        buffer = self.buffer(capacity=6)
        buffer.add_episode(episode(3, 1))
        buffer.add_episode(episode(8, 2))
        self.assertEqual(buffer.stats["loaded_steps"], 8)
        self.assertEqual(buffer.stats["loaded_episodes"], 1)
        np.testing.assert_array_equal(
            buffer._complete_eps["action"][0], episode(8, 2)["action"]
        )
        buffer.add_episode(episode(3, 3))
        self.assertEqual(buffer.stats["loaded_steps"], 3)
        self.assertEqual(buffer.stats["loaded_episodes"], 1)

    def test_none_capacity_is_unlimited_like_filename_loading(self):
        buffer = self.buffer(capacity=None)
        buffer.add_episode(episode(3, 1))
        buffer.add_episode(episode(4, 2))
        self.assertEqual(buffer.stats["loaded_steps"], 7)
        self.assertEqual(buffer.stats["loaded_episodes"], 2)

    def test_positive_capacity_still_evicts_oldest_whole_episodes(self):
        buffer = self.buffer(capacity=6)
        for marker in [1, 2, 3]:
            buffer.add_episode(episode(3, marker))
        self.assertEqual(buffer.stats["loaded_steps"], 6)
        self.assertEqual(buffer.stats["loaded_episodes"], 2)
        self.assertEqual(
            [int(ep[0, 0]) for ep in buffer._complete_eps["action"]], [2, 3]
        )

    def test_loading_an_oversized_saved_episode_does_not_evict_from_empty(self):
        path = Path(self.directory.name) / "1-20241214T120000-id-5.npz"
        np.savez_compressed(path, **episode(5, 4))
        buffer = self.buffer(capacity=3)
        self.assertEqual(buffer.stats["loaded_steps"], 5)
        self.assertEqual(buffer.stats["loaded_episodes"], 1)

    def test_negative_capacity_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "capacity"):
            self.buffer(capacity=-1)


if __name__ == "__main__":
    unittest.main()
