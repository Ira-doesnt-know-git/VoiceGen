"""Model, installer, and worker paths must belong to VoiceGen by default."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from voicegen import downloads, engine, models
from voicegen.download_worker import Reporter, install_runtime


class ModelPathsTest(unittest.TestCase):
    def paths(self, **overrides):
        environment = {key: value for key, value in os.environ.items() if not key.startswith("VOICEGEN_")}
        environment.update(overrides)
        result = subprocess.run([
            sys.executable, "-c",
            "import json; from voicegen.models import ROOT, MODEL_DIR, DRAMA_MODEL, DRAMA_PYTHON, MODEL_REPOSITORIES, model_path; "
            "print(json.dumps({'root': str(ROOT), 'models': str(MODEL_DIR), 'drama': str(DRAMA_MODEL), "
            "'python': str(DRAMA_PYTHON), 'paths': {kind: str(model_path(kind)) for kind in MODEL_REPOSITORIES}}))",
        ], cwd=models.ROOT, env=environment, capture_output=True, text=True, check=True)
        return json.loads(result.stdout)

    def test_all_default_models_and_runtimes_belong_to_voicegen(self):
        paths = self.paths()
        root = Path(paths["root"])
        self.assertEqual(len(paths["paths"]), 6)
        for path in paths["paths"].values():
            self.assertTrue(Path(path).is_relative_to(root / ".models"))
        self.assertEqual(Path(paths["drama"]), root / ".models/drama-3-4bit")
        self.assertEqual(Path(paths["python"]), root / ".runtimes/drama-3/bin/python")
        self.assertEqual(downloads.directory("drama"), models.model_path("drama"))

    def test_shared_model_override_includes_drama(self):
        with TemporaryDirectory() as temporary:
            target = Path(temporary).resolve() / "models"
            paths = self.paths(VOICEGEN_MODEL_DIR=str(target))
            for path in paths["paths"].values():
                self.assertTrue(Path(path).is_relative_to(target))
            self.assertEqual(Path(paths["drama"]), target / "drama-3-4bit")
            self.assertTrue(Path(paths["python"]).is_relative_to(models.ROOT))

    def test_explicit_drama_overrides_remain_supported(self):
        with TemporaryDirectory() as temporary:
            target = Path(temporary).resolve()
            paths = self.paths(VOICEGEN_MODEL_DIR=str(target / "models"),
                               VOICEGEN_DRAMA3_MODEL_DIR=str(target / "custom-drama"),
                               VOICEGEN_DRAMA3_PYTHON=str(target / "custom-runtime/bin/python"))
            self.assertEqual(Path(paths["drama"]), target / "custom-drama")
            self.assertEqual(paths["paths"]["drama"], paths["drama"])
            self.assertEqual(Path(paths["python"]), target / "custom-runtime/bin/python")

    def test_python_symlink_keeps_its_virtual_environment_path(self):
        with TemporaryDirectory() as temporary:
            python = Path(temporary).resolve() / "runtime/bin/python"
            python.parent.mkdir(parents=True)
            python.symlink_to(sys.executable)
            paths = self.paths(VOICEGEN_DRAMA3_PYTHON=str(python))
            self.assertEqual(paths["python"], str(python))

    def test_installer_creates_runtime_at_the_configured_local_path(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            python = root / ".runtimes/drama-3/bin/python"
            with patch("voicegen.download_worker.DRAMA_PYTHON", python), \
                 patch("voicegen.download_worker.runtime_ready", side_effect=[False, True]), \
                 patch("voicegen.download_worker.shutil.which", return_value="uv"), \
                 patch("voicegen.download_worker.subprocess.run") as run:
                install_runtime("drama", Reporter(root / "state.json"))
            self.assertTrue(python.parent.parent.parent.is_dir())
            self.assertEqual(run.call_args_list[0].args[0],
                             ["uv", "venv", "--python", sys.executable, str(python.parent.parent)])
            self.assertEqual(run.call_args_list[1].args[0],
                             ["uv", "pip", "install", "--python", str(python), "mlx-audio==0.6.5"])

    def test_drama_worker_uses_the_same_model_and_runtime_paths(self):
        worker = engine.WorkerEngine("drama-3")
        with patch.object(engine, "drama_installed", return_value=True), \
             patch.object(engine.subprocess, "Popen") as start:
            worker.start()
        command = start.call_args.args[0]
        self.assertEqual(command[0], str(models.DRAMA_PYTHON.absolute()))
        self.assertEqual(command[-1], str(models.DRAMA_MODEL.absolute()))

    def test_cli_drama_download_uses_the_same_pinned_model_location(self):
        with patch.object(sys, "argv", ["voicegen.models", "drama"]), \
             patch("huggingface_hub.snapshot_download") as download, \
             patch.object(models, "model_installed", return_value=True):
            models.main()
        self.assertEqual(download.call_args.args, (models.DRAMA_REPOSITORY,))
        self.assertEqual(download.call_args.kwargs["local_dir"], models.DRAMA_MODEL)
        self.assertEqual(download.call_args.kwargs["revision"], models.DRAMA_REVISION)


if __name__ == "__main__":
    unittest.main()
