"""Reproducible AIST++ camera-count experiments; run inside the d3ga environment.

python scripts/run_aist_experiments.py --stage smoke
python scripts/run_aist_experiments.py --stage run
Outputs, resolved configs, logs and results live under outputs/aist_camera_count.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
import shutil
import hashlib
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omegaconf import OmegaConf

CAMERAS = {3: ["c01", "c04", "c07"],
           6: ["c01", "c03", "c04", "c06", "c07", "c09"]}
EVAL_CAMERAS = ["c02", "c05", "c08"]
METHODS = ("baseline", "depth", "fsgs", "corgs", "combined")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def make_config(method, cameras, seed, output, smoke=False, iterations=5000,
                sequence=None):
    config = OmegaConf.load(ROOT / "configs/aist_quick_combined.yml")
    if sequence is not None:
        camera_dir = Path(os.environ["AIST_ROOT"]) / "annotations" / "cameras"
        mapping = dict(line.split() for line in (camera_dir / "mapping.txt").read_text().splitlines()
                       if line.strip())
        if sequence not in mapping:
            raise ValueError(f"No AIST++ camera setting for sequence {sequence}")
        config.capture_id = sequence
        config.data.prepared_root = str(Path(os.environ["AIST_ROOT"]) / "prepared" / sequence)
        config.data.camera_file = str(camera_dir / f"{mapping[sequence]}.json")
    config.data.train_cameras = CAMERAS[cameras]
    config.data.eval_cameras = EVAL_CAMERAS
    config.data.sample_all_cameras = True
    config.train.seed = seed
    config.train.shuffle = True
    config.train.warmup_steps = 0
    config.train.num_workers = 2
    config.train.tag = f"{method}_{cameras}cam_seed{seed}"
    config.train.run_dir = str(output / config.train.tag)
    config.assets = str(output / "runtime_assets")
    config.train.iterations = 30 if smoke else iterations
    config.train.checkpoint_n_steps = 10 if smoke else 1000
    config.train.log_progress_n_steps = 1000
    config.train.log_n_steps = 10
    config.train.lr_scheduler.milestones = [3000, 4500]
    config.train.depth_weight = .001 if method in ("depth", "combined") else 0.
    if not config.train.depth_weight:
        config.data.depth_root = None
    config.train.depth_start = 2 if smoke else 1000
    config.train.fsgs.enabled = method in ("fsgs", "combined")
    config.train.fsgs.start_iteration = 5 if smoke else 1000
    config.train.fsgs.interval = 5 if smoke else 1000
    config.cor_gs.enabled = method in ("corgs", "combined")
    config.cor_gs.seed = seed
    config.cor_gs.pseudo.start = 2 if smoke else 500
    config.cor_gs.pseudo.ramp = 2 if smoke else 500
    config.cor_gs.co_prune.start = 5 if smoke else 1000
    config.cor_gs.co_prune.every = 5 if smoke else 500
    config.cor_gs.co_prune.until = 35 if smoke else 4000
    return config


def preflight(config):
    import numpy as np
    import torch
    from datasets.aist_dataset import AISTDataset
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    model = Path(config.data.smplx_model)
    if not model.is_file():
        raise FileNotFoundError(model)
    dataset = AISTDataset(test_camera=config.train.test_camera, **config.data)
    if dataset.n_frames() != 100:
        raise RuntimeError(f"Expected 100 training poses; found {dataset.n_frames()}")
    if set(dataset.train_cameras) & set(dataset.eval_cameras):
        raise RuntimeError("Training and evaluation cameras overlap")
    missing = []
    required_cameras = sorted(set(dataset.train_cameras) | set(dataset.eval_cameras))
    metadata = json.loads((dataset.root / "metadata.json").read_text())
    for frame in metadata["sample_indices"]:
        for camera in required_cameras:
            for directory, extension in (("images", "jpg"), ("masks", "png")):
                path = dataset.root / directory / camera / f"{int(frame):06d}.{extension}"
                if not path.is_file():
                    missing.append(str(path))
    if config.data.depth_root:
        for frame in dataset.frame_list:
            for camera in dataset.train_cameras:
                path = Path(config.data.depth_root) / camera / f"{frame:06d}.npy"
                if not path.is_file():
                    missing.append(str(path))
                else:
                    depth = np.load(path, mmap_mode="r")
                    if not np.isfinite(depth).all():
                        raise ValueError(f"Non-finite cached depth: {path}")
    if missing:
        raise FileNotFoundError(f"{len(missing)} required files missing; first entries:\n" + "\n".join(missing[:10]))
    details = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
               "train_frames": dataset.frame_list, "eval_frames": dataset.frames[100:],
               "cameras": CAMERAS, "eval_cameras": EVAL_CAMERAS,
               "image_shape": list(dataset[0]["image"].shape)}
    print(json.dumps({k: v for k, v in details.items() if not k.endswith("frames")}, indent=2), flush=True)
    return details


def command(arguments, log, env):
    log.parent.mkdir(parents=True, exist_ok=True)
    print("Running:", " ".join(map(str, arguments)), "Log:", log, flush=True)
    started = time.perf_counter()
    with log.open("a") as stream:
        result = subprocess.run(list(map(str, arguments)), cwd=ROOT, env=env,
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        status_dir = log.parent if (log.parent / "manifest.json").exists() else log.parent.parent
        write_json(status_dir / "status.json", {"state": "failed", "log": str(log),
                   "returncode": result.returncode, "failed_utc": datetime.now(timezone.utc).isoformat()})
        print(log.read_text(errors="replace")[-10000:], flush=True)
        raise RuntimeError(f"Command failed ({result.returncode}); see {log}")
    return time.perf_counter() - started


def summarize(output):
    rows = []
    for path in sorted(output.glob("*/evaluation_*/metrics_summary.json")):
        metrics = json.loads(path.read_text())
        run_dir = path.parent.parent
        config = OmegaConf.load(run_dir / "config.yml")
        training_path = run_dir / "training_summary.json"
        training = json.loads(training_path.read_text()) if training_path.exists() else {}
        rows.append({"run": run_dir.name, "cameras": len(config.data.train_cameras),
                     "iteration": metrics["iteration"], "evaluation_images": metrics["frames"],
                     "psnr": metrics["psnr"], "ssim": metrics["ssim"], "lpips": metrics["lpips"],
                     "training_seconds": training.get("training_seconds"),
                     "peak_allocated_bytes": training.get("peak_allocated_bytes"),
                     "active_gaussians": json.dumps(training.get("active_gaussians"))})
    for row in rows:
        baseline = next((candidate for candidate in rows
                         if candidate["run"] == row["run"].replace(row["run"].split("_")[0], "baseline", 1)
                         and candidate["iteration"] == row["iteration"]), None)
        for metric in ("psnr", "ssim", "lpips"):
            sign = -1 if metric == "lpips" else 1
            row[metric + "_improvement"] = sign * (row[metric] - baseline[metric]) if baseline else None
    write_json(output / "results.json", rows)
    if rows:
        with (output / "results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "smoke", "run", "summary"), default="prepare")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/aist_camera_count")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--camera-counts", nargs="+", type=int, choices=(3, 6), default=[3, 6])
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--sequence", help="Prepared AIST++ sequence name")
    parser.add_argument("--assets-source", type=Path,
                        help="Optional existing AIST cage assets root to copy into this experiment")
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.setdefault("AIST_ROOT", str(Path.home() / "datasets/AIST++"))
    os.environ.setdefault("SMPL_MODEL", str(Path.home() / "datasets/body_models/smpl/SMPL_NEUTRAL_NUMPY.pkl"))
    env = dict(os.environ)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["CONDA_PREFIX"] = sys.prefix
    env["LD_LIBRARY_PATH"] = str(Path(sys.prefix) / "lib") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "submodules/tetra-sampler"), str(ROOT), env.get("PYTHONPATH", "")])
    output = args.output_root.resolve()
    if args.stage == "smoke":
        output = output / "smoke"
    output.mkdir(parents=True, exist_ok=True)
    if args.stage == "summary":
        print(json.dumps(summarize(output), indent=2))
        return
    methods = ["combined"] if args.stage == "smoke" else args.methods
    counts = [3] if args.stage == "smoke" else args.camera_counts
    probe_method = "combined" if {"depth", "combined"}.intersection(methods) else methods[0]
    # The smaller camera set is a subset of the larger one.
    probe = make_config(probe_method, max(counts), args.seed, output, sequence=args.sequence)
    details = preflight(probe)
    capture = probe.capture_id
    if args.assets_source:
        source = args.assets_source.resolve() / capture
        if not (source / "cages/body/cage.mesh").is_file():
            raise FileNotFoundError(f"Missing cached cage: {source}")
        shutil.copytree(source, Path(probe.assets) / capture, dirs_exist_ok=True)
    mesh = Path(probe.assets) / capture / "cages/body/cage.mesh"
    if mesh.exists():
        details["cage_sha256"] = hashlib.sha256(mesh.read_bytes()).hexdigest()
    elif not (ROOT / "submodules/tetrahedralize/build/tetra").is_file():
        raise FileNotFoundError("Build submodules/tetrahedralize or supply --assets-source with a cached AIST cage")
    manifest_path = output / "manifest.json"
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "protocol": "equal optimizer steps; shuffled exhaustive pose/camera pairs; no pose warmup",
                "seed": args.seed, "iterations": args.iterations, "data": details, "runs": []}
    configs = []
    for cameras in counts:
        for method in methods:
            config = make_config(method, cameras, args.seed, output, args.stage == "smoke",
                                 args.iterations, sequence=args.sequence)
            run_dir = Path(config.train.run_dir)
            run_dir.mkdir(parents=True, exist_ok=True)
            config_path = run_dir / "experiment.yml"
            # Preserve metadata about a completed run rather than silently overwriting it.
            if config_path.exists():
                previous = OmegaConf.load(config_path)
                if OmegaConf.to_container(previous, resolve=True) != OmegaConf.to_container(config, resolve=True):
                    raise RuntimeError(f"Configuration changed for existing run: {run_dir}; choose a new output root")
            OmegaConf.save(config, config_path, resolve=True)
            configs.append((config, config_path, run_dir))
            manifest["runs"].append({"method": method, "cameras": cameras, "config": str(config_path)})
    write_json(manifest_path, manifest)
    if args.stage == "prepare":
        print(f"Prepared {len(configs)} runs: {manifest_path}", flush=True)
        return
    command([sys.executable, "scripts/check_feature_integration.py"], output / "checks.log", env)
    command([sys.executable, "scripts/check_aist_protocol.py"], output / "protocol_checks.log", env)
    for config, config_path, run_dir in configs:
        write_json(output / "status.json", {"state": "running", "run": run_dir.name,
                   "started_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid()})
        target = int(config.train.iterations)
        expected = run_dir / "checkpoints" / f"chkpnt{target:06d}.pth"
        if not expected.exists():
            command([sys.executable, "train.py", config_path], run_dir / "train.log", env)
        if args.stage == "smoke":
            # Real checkpoint resume after expansion/pruning, at unchanged schedule.
            command([sys.executable, "train.py", config_path, "train.iterations=40"], run_dir / "resume.log", env)
            target = 40
        metrics_path = run_dir / f"evaluation_{target:06d}" / "metrics_summary.json"
        if not metrics_path.exists():
            command([sys.executable, "evaluate.py", config_path, target], run_dir / "evaluate.log", env)
        rows = summarize(output)
        print(f"Completed {run_dir.name}; {len(rows)} results saved", flush=True)
    print(f"Experiment stage complete. Results: {output / 'results.csv'}", flush=True)
    write_json(output / "status.json", {"state": "complete", "runs": len(configs),
               "finished_utc": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    main()
