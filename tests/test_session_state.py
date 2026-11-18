import os
import shutil
import tempfile
import unittest

from src.logic.session_state import (
    add_recent_path,
    get_last_value,
    get_recent_paths,
    load_session_state,
    save_session_state,
    set_last_value,
)


class TestSessionState(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.state_file = os.path.join(self.test_dir, ".state.json")

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_empty_load(self):
        state = load_session_state(self.state_file)
        self.assertEqual(state, {})

    def test_save_and_get_value(self):
        saved = save_session_state({"test_key": "test_val"}, file_path=self.state_file)
        self.assertTrue(saved)
        self.assertEqual(get_last_value("test_key", file_path=self.state_file), "test_val")
        self.assertEqual(get_last_value("missing_key", default="fallback", file_path=self.state_file), "fallback")

    def test_set_last_value_update(self):
        set_last_value("alpha", 123, file_path=self.state_file)
        set_last_value("beta", 456, file_path=self.state_file)
        self.assertEqual(get_last_value("alpha", file_path=self.state_file), 123)
        self.assertEqual(get_last_value("beta", file_path=self.state_file), 456)

    def test_recent_paths(self):
        d1 = os.path.join(self.test_dir, "dir1")
        d2 = os.path.join(self.test_dir, "dir2")
        os.makedirs(d1)
        os.makedirs(d2)

        add_recent_path("recent_dirs", d1, max_items=3, file_path=self.state_file)
        add_recent_path("recent_dirs", d2, max_items=3, file_path=self.state_file)
        add_recent_path("recent_dirs", d1, max_items=3, file_path=self.state_file)

        recent = get_recent_paths("recent_dirs", file_path=self.state_file)
        # d1 should be front because it was added last, and deduplicated
        self.assertEqual(recent, [d1, d2])


if __name__ == "__main__":
    unittest.main()
