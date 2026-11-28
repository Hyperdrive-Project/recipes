"""The untrusted HumanEval process must have a filesystem boundary before it runs."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from correctness import graders


class GraderIsolation(unittest.TestCase):
    def test_no_backend_is_an_infrastructure_failure(self):
        with patch.object(graders, "sandbox_command", return_value=()):
            self.assertEqual(graders.run_sandboxed("pass")["status"], "infrastructure-error")

    def test_os_boundary_and_completed_checks(self):
        if graders.sandbox_method() != "bwrap":
            self.skipTest("requires functioning unprivileged Linux namespaces")
        with tempfile.NamedTemporaryFile() as marker:
            path = str(Path(marker.name).resolve())
            probe = f"from pathlib import Path\nassert not Path({path!r}).exists()"
            self.assertEqual(graders.run_sandboxed(probe)["status"], "passed")
        self.assertEqual(graders.run_sandboxed("raise SystemExit(0)")["status"], "failed")
        self.assertEqual(graders.run_sandboxed("raise SystemExit(42)")["status"], "failed")
        self.assertEqual(graders.run_sandboxed("assert False")["status"], "failed")
