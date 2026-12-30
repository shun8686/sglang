import os
import unittest
from pathlib import Path

from .server_runner import PrerequisiteError, load_config

CONFIG_ENV = "DCP_GREYBOX_CONFIG"


class DcpGreyboxMixin:
    """Shared config loading and unittest helpers for the DCP greybox tests."""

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
        try:
            cls.config = load_config(cls.config_path)
        except PrerequisiteError as exc:
            raise unittest.SkipTest(str(exc))

    def _load_config(self):
        return self.config

    def _require(self, requirement, *args, **kwargs):
        """Call a prerequisite check and skip the test when it is not met."""
        try:
            return requirement(*args, **kwargs)
        except PrerequisiteError as exc:
            self.skipTest(str(exc))

    def _assert_checks(self, checker):
        """Save the checker's results and fail the test with its failed checks."""
        checker.finish()
        failures = [item for item in checker.items if not item["ok"]]
        if failures:
            details = "\n".join(
                f"{item['label']}: {item['detail']}" if item["detail"] else item["label"]
                for item in failures
            )
            self.fail(f"{checker.name} 失败:\n{details}")
