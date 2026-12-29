import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

GREYBOX_DIR = Path(__file__).resolve().parent
CONFIG_ENV = "DCP_GREYBOX_CONFIG"


class DcpGreyboxMixin:
    """Shared config loading and subprocess runner for the DCP greybox tests."""

    @classmethod
    def setUpClass(cls):
        config_path = os.environ.get(CONFIG_ENV)
        if not config_path:
            raise unittest.SkipTest(
                f"set {CONFIG_ENV} to run the low-cost DCP greybox suite"
            )
        cls.config_path = str(Path(config_path).expanduser().resolve())
        if not Path(cls.config_path).is_file():
            raise unittest.SkipTest(
                f"{CONFIG_ENV} does not point to a file: {cls.config_path}"
            )

    def _load_config(self):
        return json.loads(Path(self.config_path).read_text(encoding="utf-8"))

    def _run_script(self, script, *extra_args):
        result = subprocess.run(
            [
                sys.executable,
                str(GREYBOX_DIR / script),
                "--config",
                self.config_path,
                *extra_args,
            ],
            cwd=str(GREYBOX_DIR),
            text=True,
            capture_output=True,
        )
        output = result.stdout + result.stderr
        if result.returncode == 2:
            self.skipTest(output.strip() or f"{script}: prerequisite not met")
        self.assertEqual(result.returncode, 0, output)
        return output
