"""Use synthetic inputs only. Never log the contents of a finding."""
import gzip
import io
import unittest
import zipfile
from privacy import inspect, private, LIMIT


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

    def test_archives(self):
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as archive:
            archive.writestr("records.gz", gzip.compress(b"someone@" + b"gmail.com"))
        self.assertTrue(inspect(out.getvalue(), [LIMIT]))
        self.assertFalse(inspect(gzip.compress(b"synthetic example"), [LIMIT]))
        with self.assertRaises(ValueError):
            inspect(gzip.compress(bytes(512)), [128])


if __name__ == "__main__":
    unittest.main()
