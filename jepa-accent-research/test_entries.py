from src.entries import update
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


class Journal(unittest.TestCase):
    def test_retains_future(self):
        with TemporaryDirectory() as root:
            f = Path(root) / "j.md"
            f.write_text("intro\n\n## CLP-01\nold\n\n## later\nkept\n")
            for i in range(2):
                update(f, "## CLP-01\nnew\n")
            self.assertEqual(
                f.read_text(), "intro\n\n## CLP-01\nnew\n\n## later\nkept\n"
            )
