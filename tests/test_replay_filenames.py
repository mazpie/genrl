from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools.replay import count_episodes, get_idx, get_length, load_filenames


class ReplayFilenameTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = (
            Path(self.temporary.name) / "experiment-with-dashes_and_underscores"
        )
        self.directory.mkdir()

    def save(self, name, directory=None):
        path = (directory or self.directory) / name
        np.savez_compressed(path, action=np.zeros((3, 1), np.float32))
        return path

    def test_getters_accept_full_paths_in_both_supported_formats(self):
        for name in ["7-20241214T120000-id-12.npz", "7_20241214T120000_id_12.npz"]:
            with self.subTest(name=name):
                path = self.directory / name
                self.assertEqual(get_idx(path), 7)
                self.assertEqual(get_length(path), 12)

    def test_stem_getter_inputs_still_work(self):
        for stem in ["7-20241214T120000-id-12", "7_20241214T120000_id_12"]:
            with self.subTest(stem=stem):
                self.assertEqual(get_idx(stem), 7)
                self.assertEqual(get_length(stem), 12)

    def test_count_underscore_files_under_a_hyphenated_directory(self):
        self.save("1_20241214T120000_id_3.npz")
        self.save("2_20241214T120000_id_5.npz")
        self.assertEqual(count_episodes(self.directory), (2, 6))

    def test_stems_with_dots_keep_their_full_identifier(self):
        for stem in ["7-2024.12.14T120000-id-12", "7_2024.12.14T120000_id_12"]:
            with self.subTest(stem=stem):
                self.assertEqual(get_idx(stem), 7)
                self.assertEqual(get_length(stem), 12)

    def test_count_mixed_filename_formats(self):
        self.save("1-20241214T120000-id-3.npz")
        self.save("2_20241214T120000_id_5.npz")
        self.assertEqual(count_episodes(self.directory), (2, 6))

    def test_capacity_loading_uses_filename_instead_of_parent_separator(self):
        first = self.save("1_20241214T120000_id_3.npz")
        last = self.save("2_20241214T120000_id_5.npz")
        self.assertEqual(
            load_filenames(self.directory, capacity=3, load_first=True), [first]
        )
        self.assertEqual(load_filenames(self.directory, capacity=3), [last])

    def test_recursive_capacity_loading_uses_each_basename(self):
        nested = self.directory / "nested-with-dashes"
        nested.mkdir()
        first = self.save("1_20241214T120000_id_3.npz", nested)
        last = self.save("2_20241214T120000_id_5.npz", nested)
        self.assertEqual(
            load_filenames(self.directory, capacity=3, load_recursive=True), [last]
        )
        self.assertEqual(
            load_filenames(
                self.directory, capacity=3, load_first=True, load_recursive=True
            ),
            [first],
        )

    def test_hyphenated_files_keep_existing_count_and_capacity_behavior(self):
        first = self.save("1-20241214T120000-id-3.npz")
        last = self.save("2-20241214T120000-id-5.npz")
        self.assertEqual(count_episodes(self.directory), (2, 6))
        self.assertEqual(
            load_filenames(self.directory, capacity=3, load_first=True), [first]
        )
        self.assertEqual(load_filenames(self.directory, capacity=3), [last])

    def test_empty_directory_still_has_zero_episodes(self):
        self.assertEqual(count_episodes(self.directory), (0, 0))
        self.assertEqual(load_filenames(self.directory, capacity=3), [])


if __name__ == "__main__":
    unittest.main()
