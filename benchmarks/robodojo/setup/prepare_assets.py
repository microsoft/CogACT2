"""Prepare native planner configs with this runtime's absolute asset paths."""
from pathlib import Path
import shutil
import subprocess
import sys
import yaml


def prepare(root, source):
    assets = root / "Assets"
    for name in ("Robots", "Object", "Material", "Eval_Layout"):
        if not (source / name).is_dir():
            raise FileNotFoundError(source / name)
    assets.mkdir(exist_ok=True)
    if not assets.samefile(source):
        if assets.is_symlink():
            raise ValueError(f"{assets} already points to a different asset collection")
        for entry in source.iterdir():
            if entry.name == "Robots":
                continue
            target = assets / entry.name
            if not target.exists():
                target.symlink_to(entry, target_is_directory=entry.is_dir())
            elif not target.samefile(entry):
                raise ValueError(f"{target} already selects different assets")
        # The upstream generator writes beside its templates. Keep the robot
        # files local when several runtimes share a read-only asset collection.
        shutil.copytree(source / "Robots", assets / "Robots", dirs_exist_ok=True)
    robots = assets / "Robots"
    if (robots / "x5/curobo_tmp.yml").is_file():
        subprocess.run([sys.executable, root / "utils/update_embodiment_config_path.py"],
                       cwd=root, stdin=subprocess.DEVNULL, check=True)
    # Upstream logs template write errors without returning a failure code.
    cfg = yaml.safe_load((robots / "x5/curobo.yml").read_text())["robot_cfg"]["kinematics"]
    if not Path(cfg["urdf_path"]).is_file() or not Path(cfg["asset_root_path"]).is_dir():
        raise ValueError("The generated X5 planner config must resolve its URDF and robot assets")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
