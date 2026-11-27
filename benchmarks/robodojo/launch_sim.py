"""Run the native client with Kit rendering on the selected CUDA GPU."""
import os
from pathlib import Path
import runpy
import sys


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    native_main = sys.argv.pop(1)
    wrapper = str(Path(__file__).resolve())
    original = AppLauncher._create_app

    def create_app(launcher):
        launcher._sim_app_config.update(active_gpu=int(os.environ["ROBODOJO_RENDER_GPU"]),
                                        physics_gpu=0, multi_gpu=False)
        original(launcher)
        # The native client re-execs sys.argv on a fatal PhysX restart.
        sys.argv[:1] = [wrapper, native_main]

    AppLauncher._create_app = create_app
    runpy.run_path(native_main, run_name="__main__")
