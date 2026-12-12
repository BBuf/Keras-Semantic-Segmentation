"""Dependency-free checks for the command-line options shared by both trainers."""

import argparse
import contextlib
import io
import sys
import unittest
from unittest.mock import Mock, patch

from utils.training_devices import add_device_options, training_model


class TrainingDevicesTest(unittest.TestCase):
    def setUp(self):
        self.parser = argparse.ArgumentParser()
        add_device_options(self.parser)
        self.model = object()

    def test_default_single_device(self):
        with patch.dict(sys.modules, {"keras.utils": None}):
            for argv in ([], ["--multi_gpus", "True", "--gpu_count", "1"]):
                args = self.parser.parse_args(argv)
                self.assertIs(training_model(self.model, args), self.model)

    def test_disable_replication(self):
        for flag in ("False", "0", "no"):
            args = self.parser.parse_args(["--gpu_count", "2", "--multi_gpus", flag])
            self.assertIs(training_model(self.model, args), self.model)

    def test_multiple_devices(self):
        wrapper = Mock()
        with patch.dict(sys.modules, {"keras.utils": wrapper}):
            args = self.parser.parse_args(["--gpu_count", "2"])
            selected = training_model(self.model, args)
        wrapper.multi_gpu_model.assert_called_once_with(self.model, gpus=2)
        self.assertIs(selected, wrapper.multi_gpu_model.return_value)

    def test_invalid_arguments(self):
        for argv in (["--gpu_count", "0"], ["--gpu_count", "-1"], ["--multi_gpus", "maybe"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parser.parse_args(argv)


if __name__ == "__main__":
    unittest.main()
