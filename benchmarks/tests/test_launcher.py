"""Exercise the real shell launcher with a tiny HTTP server and fake episodes."""
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch


class LauncherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.benchmarks = self.root / "code/benchmarks"
        (self.benchmarks / "inference").mkdir(parents=True)
        (self.benchmarks / "libero").mkdir()
        shutil.copyfile(Path(__file__).resolve().parents[1] / "run.sh", self.benchmarks / "run.sh")
        self.runtime = self.root / "runtime"
        for name in ("env-model", "env-sim"):
            python = self.runtime / name / "bin/python"
            python.parent.mkdir(parents=True)
            python.symlink_to(sys.executable)
        (self.root / "checkpoint").mkdir()
        self.output = self.root / "evaluation"
        (self.benchmarks / "inference/inference.py").write_text(textwrap.dedent('''\
            import argparse, os
            from http.server import BaseHTTPRequestHandler, HTTPServer
            from pathlib import Path
            parser = argparse.ArgumentParser()
            parser.add_argument('--port', type=int)
            args, _ = parser.parse_known_args()
            Path(os.environ['FIXTURE_PID']).write_text(str(os.getpid()))
            class Handler(BaseHTTPRequestHandler):
                def do_GET(self):
                    with open(os.environ['FIXTURE_REQUESTS'], 'a') as log:
                        print(self.path, file=log)
                    if self.path != '/config':
                        self.send_error(404)
                        return
                    body = b'{}'
                    self.send_response(200)
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
            HTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
        '''))
        (self.benchmarks / "libero/evaluate.py").write_text(textwrap.dedent('''\
            import json, os, sys
            from pathlib import Path
            output = Path(sys.argv[sys.argv.index('--output') + 1])
            output.mkdir()
            (output / 'manifest.json').write_text(json.dumps({'episodes': 1, 'successes': 1}))
            sys.exit(int(os.environ['FIXTURE_EVAL_EXIT']))
        '''))
        (self.benchmarks / "libero/summarize.py").write_text(textwrap.dedent('''\
            import json, os, sys
            from pathlib import Path
            manifest = Path(sys.argv[1])
            manifest.with_name('summary-called').touch()
            if int(os.environ['FIXTURE_SUMMARY_EXIT']):
                sys.exit(int(os.environ['FIXTURE_SUMMARY_EXIT']))
            data = json.loads(manifest.read_text())
            print(json.dumps(dict(data, success_rate=data['successes'] / data['episodes'])))
        '''))

    def launch(self, eval_exit=0, summary_exit=0):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        env = dict(os.environ, FIXTURE_PID=str(self.root / "server.pid"),
                   FIXTURE_REQUESTS=str(self.root / "requests"),
                   FIXTURE_EVAL_EXIT=str(eval_exit), FIXTURE_SUMMARY_EXIT=str(summary_exit))
        command = ["bash", str(self.benchmarks / "run.sh"), "libero", "evaluate",
                   "--runtime", str(self.runtime), "--checkpoint", str(self.root / "checkpoint"),
                   "--output", str(self.output), "--port", str(port)]
        with subprocess.Popen(command, cwd=self.root, env=env, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, start_new_session=True) as process:
            try:
                stdout, stderr = process.communicate(timeout=25)
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.communicate(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.communicate()
        pid = int((self.root / "server.pid").read_text())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)  # The public launcher must reap its owned server.
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)

    def test_launcher_checks_readiness_and_writes_score(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads((self.output / "summary.json").read_text()),
                         {"episodes": 1, "successes": 1, "success_rate": 1.0})
        self.assertEqual((self.root / "requests").read_text().splitlines(), ["/config"])
        self.assertEqual({p.name for p in self.output.iterdir()},
                         {"manifest.json", "summary-called", "summary.json"})

    def test_launcher_forwards_hub_checkpoint_to_model_process(self):
        recorder = self.root / "record_args.py"
        recorder.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n")
        repo_id = "microsoft/CogACT2-LIBERO"
        for source in (repo_id, "https://huggingface.co/" + repo_id):
            with self.subTest(source=source):
                result = subprocess.run(
                    ["bash", str(self.benchmarks / "run.sh"), "libero", "evaluate", "--checkpoint", source,
                     "--runtime", str(self.runtime), "--output", str(self.output), "--port", "0"],
                    env=dict(os.environ, COGACT_MODEL_SERVER=str(recorder)), cwd=self.root,
                    capture_output=True, text=True, timeout=10,
                )
                self.assertIn("Model failed to start", result.stderr)
                args = json.loads(self.output.with_suffix(".server.log").read_text())
                self.assertEqual(args[args.index("--checkpoint") + 1], source)

    def test_active_conda_environment_serves_a_simulator_only_runtime(self):
        active = self.root / "shared inference"
        (self.runtime / "env-model").rename(active)
        with patch.dict(os.environ, CONDA_PREFIX=str(active), VIRTUAL_ENV=""):
            result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.output / "summary.json").is_file())

    def test_evaluator_failure_stops_before_summary(self):
        result = self.launch(eval_exit=3)
        self.assertEqual(result.returncode, 3)
        self.assertFalse((self.output / "summary-called").exists())

    def test_scorer_failure_fails_the_launcher(self):
        result = self.launch(summary_exit=7)
        self.assertEqual(result.returncode, 7)
        self.assertTrue((self.output / "summary-called").exists())


if __name__ == "__main__":
    unittest.main()
