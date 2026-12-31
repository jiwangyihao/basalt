import errno
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

import cold_layout as cl


class OverlayOutput(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.target = self.root / "cold.bin"
        real_open = os.open
        self.error = errno.EOPNOTSUPP

        def overlay(path, flags, *args, **kwargs):
            if flags & os.O_TMPFILE == os.O_TMPFILE:
                raise OSError(self.error, "injected")
            return real_open(path, flags, *args, **kwargs)

        mock = patch.object(os, "open", overlay)
        mock.start()
        self.addCleanup(mock.stop)

    def test_publish(self):
        for code in (errno.EOPNOTSUPP, errno.EISDIR, errno.EINVAL, errno.ENOENT):
            with self.subTest(code=code):
                self.error = code
                with cl.atomic_output(self.target, 3) as f:
                    f.write(b"abc")
                    self.assertFalse(self.target.exists())
                    self.assertTrue(next(self.root.iterdir()).name.startswith("."))
                self.assertEqual(list(self.root.iterdir()), [self.target])
                self.assertEqual(self.target.read_bytes(), b"abc")
                self.assertEqual(stat.S_IMODE(self.target.stat().st_mode), 0o600)
                self.target.unlink()

    def test_competing_publisher(self):
        with self.assertRaises(FileExistsError):
            with cl.atomic_output(self.target, 3) as f:
                f.write(b"new")
                self.target.write_bytes(b"old")
        with self.assertRaisesRegex(ValueError, "already exists"):
            with cl.atomic_output(self.target, 3):
                self.fail("opened existing target")
        self.assertEqual(self.target.read_bytes(), b"old")
        self.assertEqual(list(self.root.iterdir()), [self.target])

    def test_abort(self):
        with self.assertRaises(InterruptedError):
            with cl.atomic_output(self.target, 3) as f:
                f.write(b"x")
                raise InterruptedError
        self.assertFalse(list(self.root.iterdir()))

    def test_no_fallback_on_io_error(self):
        self.error = errno.EIO
        with self.assertRaises(OSError) as caught:
            with cl.atomic_output(self.target, 3):
                self.fail("unexpected fallback")
        self.assertEqual(caught.exception.errno, errno.EIO)
        self.assertFalse(list(self.root.iterdir()))
