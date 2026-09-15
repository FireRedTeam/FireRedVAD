"""CLI entry-point regressions without PyTorch or model weights.

Run from the repository root: python -m unittest discover -s tests -v
Requires the existing soundfile and textgrid dependencies. Only model modules
are replaced; CLI parsing, input discovery, audio reads and output I/O are real.
"""

import importlib
import json
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock


class OutputCases:
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        previous_cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous_cwd)
        with wave.open("input.wav", "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(b"\x00\x00" * 16000)

        # Package initialization eagerly imports all three model modules.
        # Scope their substitutes (and imported CLI modules) to this test.
        modules = mock.patch.dict(sys.modules)
        modules.start()
        self.addCleanup(modules.stop)
        for name in list(sys.modules):
            if name == "fireredvad" or name.startswith("fireredvad."):
                del sys.modules[name]
        self.factories = {}
        for task, class_name in (("vad", "FireRedVad"),
                                 ("stream_vad", "FireRedStreamVad"),
                                 ("aed", "FireRedAed")):
            module = ModuleType(f"fireredvad.{task}")
            factory = mock.Mock(name=class_name, spec=["from_pretrained"])
            setattr(module, class_name, factory)
            setattr(module, f"{class_name}Config", SimpleNamespace)
            sys.modules[module.__name__] = module
            self.factories[task] = factory
        self.cli = importlib.import_module(f"fireredvad.bin.{self.task}")
        self.factory = self.factories[self.task]
        self.model = self.factory.from_pretrained.return_value
        self.result = {"dur": 1.0, "timestamps": [[0.1, 0.5]], "wav_path": "input.wav"}
        self.model.detect.return_value = (self.result, [0.9])
        self.model.detect_full.return_value = ([], self.result)
        frame_type = importlib.import_module(
            "fireredvad.core.stream_vad_postprocessor"
        ).StreamVadFrameResult
        self.frame = frame_type(frame_idx=1, is_speech=True, raw_prob=0.9, smoothed_prob=0.9)
        self.model.detect_frame.return_value = self.frame
        self.model.detect_chunk.return_value = [self.frame]
        self.model.results_to_timestamps.return_value = self.result["timestamps"]

    def arguments(self, output=None):
        argv = ["--wav_path", "input.wav", "--model_dir", "unused-model"]
        if output is not None:
            argv.extend(["--output", str(output)])
        return self.cli.parser.parse_args(argv)

    def assert_inference(self, args):
        self.factory.from_pretrained.assert_called_once()
        model_dir, config = self.factory.from_pretrained.call_args.args
        self.assertEqual(model_dir, "unused-model")
        self.assertEqual(config.use_gpu, args.use_gpu)
        self.assertEqual(config.speech_threshold, args.speech_threshold)
        if self.task == "vad":
            self.model.detect.assert_called_once_with("input.wav")
        else:
            self.assertEqual(args.stream_vad_mode, "all")
            self.model.detect_full.assert_called_once_with("input.wav")
            self.assertEqual(self.model.reset.call_count, 2)
            self.assertEqual(self.model.detect_frame.call_count, 98)
            self.assertEqual(self.model.detect_chunk.call_count, 10)
            self.assertEqual(self.model.results_to_timestamps.call_count, 2)
            for call in self.model.detect_frame.call_args_list:
                self.assertEqual(call.args[0].shape, (400,))
                self.assertEqual(str(call.args[0].dtype), "int16")
            self.assertEqual(self.model.results_to_timestamps.call_args.args[0], [self.frame] * 98)
        for task, factory in self.factories.items():
            if task != self.task:
                factory.from_pretrained.assert_not_called()

    def check_output(self, output=None):
        args = self.arguments(output)
        if output is None:
            self.assertEqual(args.output, "vad_output")
        self.cli.main(args)
        self.assert_inference(args)
        expected = dict(self.result)
        if self.task == "stream_vad":
            expected = {"uttid": "input", "wav_path": "input.wav", "dur": 1.0,
                        "timestamps": self.result["timestamps"]}
        text = Path(args.output).read_text()
        self.assertEqual(text, json.dumps(expected, ensure_ascii=False) + "\n")
        self.assertEqual(json.loads(text), expected)
        self.assertEqual(
            {p for p in self.root.rglob("*") if p.is_file()},
            {self.root / "input.wav", Path(args.output).resolve()},
        )

    def test_default_output(self):
        self.check_output()

    def test_basename_output(self):
        self.check_output("result.jsonl")

    def test_dot_relative_output(self):
        self.check_output("./result.jsonl")

    def test_nested_output(self):
        self.check_output("nested/results.jsonl")

    def test_absolute_output(self):
        self.check_output(self.root / "absolute" / "result.jsonl")

    def test_disabled_output(self):
        args = self.arguments("")
        self.cli.main(args)
        self.assert_inference(args)
        self.assertEqual(list(self.root.iterdir()), [self.root / "input.wav"])

    def test_parent_is_file(self):
        Path("blocked").write_text("keep")
        with self.assertRaises(FileExistsError):
            self.cli.main(self.arguments("blocked/result.jsonl"))
        self.factory.from_pretrained.assert_not_called()
        self.assertEqual(Path("blocked").read_text(), "keep")

    def test_existing_output_is_overwritten(self):
        Path("result.jsonl").write_text("stale output" * 100)
        self.check_output("./result.jsonl")

    def test_output_is_directory(self):
        Path("existing").mkdir()
        with self.assertRaises(IsADirectoryError):
            self.cli.main(self.arguments("./existing"))
        self.factory.from_pretrained.assert_not_called()
        self.assertTrue(Path("existing").is_dir())


class VadOutputTests(OutputCases, unittest.TestCase):
    task = "vad"


class StreamVadOutputTests(OutputCases, unittest.TestCase):
    task = "stream_vad"


if __name__ == "__main__":
    unittest.main()
