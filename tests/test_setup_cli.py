import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vts_nvidia_linux import cli
from vts_nvidia_linux.setup_runtime import setup, install_file, digest


class SetupTests(unittest.TestCase):
    def test_dry_run_is_read_only(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "new"
            setup(p, p / "prefix", dry_run=True)
            self.assertFalse(p.exists())

    def test_atomic_install_does_not_overwrite_link_target(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / "source"
            original = root / "original"
            dst = root / "target.dll"
            src.write_bytes(b"new runtime")
            original.write_bytes(b"existing file")
            dst.symlink_to(original)
            install_file(src, dst)
            self.assertEqual(dst.read_bytes(), b"new runtime")
            self.assertEqual(original.read_bytes(), b"existing file")
            self.assertFalse(dst.is_symlink())
            self.assertEqual(digest(dst), digest(src))

    def test_run_wires_config_and_native_options(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("vts_nvidia_linux.cli.subprocess.call", return_value=0) as call,
        ):
            rc = cli.main(
                [
                    "--data-dir",
                    d,
                    "run",
                    "--preprocess",
                    "muted",
                    "--filter",
                    "311",
                    "--link-blinks",
                    "right",
                    "--flip-yaw",
                ]
            )
            self.assertEqual(rc, 0)
            cmd = call.call_args.args[0]
            self.assertIn("vts_nvidia_linux.bridge", cmd)
            self.assertIn("vts_nvidia_linux.native", cmd)
            self.assertIn("--flip-yaw", cmd)
            self.assertEqual(cmd[cmd.index("--link-blinks") + 1], "right")
            self.assertEqual(cmd[cmd.index("--preprocess") + 1], "muted")
            self.assertEqual(cmd[cmd.index("--filter") + 1], "311")
