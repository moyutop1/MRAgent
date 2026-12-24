import sys
import unittest
from unittest.mock import patch

from utility import run_write_v9 as runner


class WriteV9RunnerTests(unittest.TestCase):
    def commands(self, *args):
        with patch.object(sys, "argv", ["run_write_v9", "--dry-run", *args]), \
                patch("builtins.print") as log, patch.object(runner.subprocess, "run") as run:
            runner.main()
        run.assert_not_called()
        return [call.args[0] for call in log.call_args_list]

    def test_release_and_stages(self):
        commands = self.commands("--stage", "all")
        self.assertEqual(len(commands), 7)
        self.assertIn("rejudge_write_lifecycle_pairs", commands[0])
        self.assertIn("--balance-mode operation-label", commands[1])
        for command, split in zip(commands[2:5], runner.BUNDLES):
            self.assertIn("--split " + split, command)
        train, export = commands[-2:]
        self.assertIn("--flip-loss endpoint --flip-ratio 20", train)
        self.assertIn("--development-data " + str(runner.BUNDLES["validation"]), train)
        self.assertIn("model.best_development.pt", export)
        self.assertNotIn(str(runner.BUNDLES["test"]), train + export)

    def test_same_data_controls_do_not_repeat_judging(self):
        commands = self.commands("--stage", "train", "--variants", "control", "endpoint")
        self.assertEqual(len(commands), 4)
        self.assertIn("--flip-loss difference", commands[0])
        self.assertIn("--flip-loss endpoint", commands[2])
        self.assertNotIn("--flip-ratio", " ".join(commands))
        self.assertNotIn("rejudge", " ".join(commands))
        for cmd in commands[::2]:
            self.assertIn(str(runner.BUNDLES["train"]), cmd)
