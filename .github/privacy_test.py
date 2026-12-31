"""Use synthetic inputs only. Never log the contents of a finding."""
import contextlib
import gzip
import io
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock
import zipfile
from privacy import inspect, private, scan, LIMIT


class Checks(unittest.TestCase):
    def test_metadata(self):
        self.assertTrue(private(b"Co-authored-by: Test <name@" + b"domain.test>", True))
        self.assertFalse(private(b"bot@users.noreply.github.com", True))
        self.assertFalse(private(b"Co-authored-by: Bot <noreply@anthropic.com>", True))
        self.assertFalse(private(b"https://example.org", True))

    def test_paths(self):
        for prefix in (b"/" + b"Users/", b"/" + b"home/", b"C:" + b"\\Users\\"):
            self.assertTrue(private(prefix + b"person" + prefix[-1:] + b"file"))
        self.assertFalse(private(b"/home/app/data"))
        self.assertTrue(private(b"someone@" + b"gmail.com.txt"))
        self.assertFalse(private(b"icon@gmail.company/logo.png"))

    def test_archives(self):
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as archive:
            archive.writestr("records.gz", gzip.compress(b"someone@" + b"gmail.com"))
        self.assertTrue(inspect(out.getvalue(), [LIMIT]))
        self.assertFalse(inspect(gzip.compress(b"synthetic example"), [LIMIT]))
        with self.assertRaises(ValueError):
            inspect(gzip.compress(bytes(512)), [128])

    def test_new_path_for_existing_content(self):
        """A private path must be found even when its content is already in the repository."""
        identity = {f"GIT_{who}_{key}": value for who in ("AUTHOR", "COMMITTER")
                    for key, value in (("NAME", "Test"), ("EMAIL", "test@users.noreply.github.com"))}

        def git(*args):
            return subprocess.check_output(["git", *args], text=True).strip()

        def commit(*paths):
            for path in map(Path, paths):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("same content")
            git("add", "-A")
            git("-c", "commit.gpgsign=false", "commit", "-qm", "Test")
            return git("rev-parse", "HEAD")

        def found(base):
            with contextlib.redirect_stdout(io.StringIO()):
                return scan(["HEAD", "^" + base])

        self.addCleanup(os.chdir, os.getcwd())
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, identity):
            os.chdir(folder)
            git("init", "-q")
            first = commit("a.txt")
            second = commit("folder/b \u00e9.txt")
            self.assertEqual(found(first), 0)
            third = commit("someone@" + "gmail.com.txt")
            self.assertEqual(found(second), 1)
            fourth = commit("copy/" + "home/person/c.txt")
            self.assertEqual(found(third), 1)
            git("rm", "-rq", "copy")
            commit("d.txt")
            self.assertEqual(found(fourth), 0)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(scan(["--all"]), 1)
            os.chdir("/")


if __name__ == "__main__":
    unittest.main()
