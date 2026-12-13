from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

from dm_env import specs
import numpy as np
import torch

from tools.replay import ReplayBuffer, make_replay_loader


DATA_SPECS = [
    specs.Array((1,), np.float32, name) for name in ["action", "reward", "discount"]
]


class UnreadableEpisodeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def path(self, index):
        return self.directory / "{}-20241214T120000-id-4.npz".format(index)

    def save(self, index, marker=2, dtype=np.float32):
        np.savez_compressed(
            self.path(index),
            action=np.full((4, 1), marker, dtype),
            reward=np.ones(4, np.float32),
            discount=np.ones((4, 1), np.float32),
        )

    def buffer(self):
        return ReplayBuffer(
            DATA_SPECS,
            [],
            self.directory,
            capacity=100,
            length=2,
            minlen=2,
            maxlen=2,
            device="cpu",
        )

    def test_truncated_archive_does_not_crash_initialization(self):
        self.path(1).write_bytes(b"PK\x03\x04truncated archive")
        output = io.StringIO()
        with redirect_stdout(output):
            buffer = self.buffer()
        self.assertIn("Could not load episode", output.getvalue())
        self.assertEqual(buffer.stats["loaded_episodes"], 0)
        self.assertEqual(buffer.stats["loaded_steps"], 0)

    def test_healthy_episode_after_unreadable_file_is_loaded_and_sampled(self):
        self.path(1).write_bytes(b"PK\x03\x04truncated archive")
        self.save(2)
        buffer = self.buffer()
        self.assertEqual(buffer.stats["loaded_episodes"], 1)
        self.assertEqual(buffer.stats["loaded_steps"], 4)
        batch = next(iter(make_replay_loader(buffer, 1)))
        self.assertTrue(torch.all(batch["action"] == 2))
        self.assertEqual(batch["reward"].shape, (1, 2, 1))

    def test_unreadable_file_between_healthy_files_does_not_end_loading(self):
        self.save(1, marker=1)
        self.path(2).write_bytes(b"not a numpy archive")
        self.save(3, marker=3)
        buffer = self.buffer()
        self.assertEqual(buffer.stats["loaded_episodes"], 2)
        self.assertEqual(buffer.stats["loaded_steps"], 8)
        self.assertEqual(
            [int(ep[0, 0]) for ep in buffer._complete_eps["action"]], [1, 3]
        )

    def test_failed_store_keeps_existing_loaded_data_and_counters(self):
        self.save(1)
        buffer = self.buffer()
        before = buffer.stats.copy()
        original = buffer._complete_eps["action"][0].copy()
        self.path(2).write_bytes(b"not a numpy archive")
        self.assertFalse(buffer.store_episode(filename=self.path(2)))
        self.assertEqual(buffer.stats, before)
        np.testing.assert_array_equal(buffer._complete_eps["action"][0], original)

    def test_empty_archive_is_skipped(self):
        np.savez_compressed(self.path(1))
        self.save(2)
        buffer = self.buffer()
        self.assertEqual(buffer.stats["loaded_episodes"], 1)
        self.assertEqual(buffer.stats["loaded_steps"], 4)

    def test_healthy_archive_retains_reward_reshaping(self):
        self.save(1)
        buffer = self.buffer()
        self.assertEqual(buffer.stats["loaded_episodes"], 1)
        self.assertEqual(buffer._complete_eps["reward"][0].shape, (4, 1))

    def test_spec_mismatch_is_still_reported(self):
        self.save(1, dtype=np.float64)
        with self.assertRaisesRegex(AssertionError, "action"):
            self.buffer()


if __name__ == "__main__":
    unittest.main()
