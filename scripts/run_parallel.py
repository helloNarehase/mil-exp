from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import time
from dataclasses import dataclass, replace
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BACKBONES = ("eupe_vitb16", "dinov3", "tipsv2", "pe-core", "pe-lang", "clip", "siglip")
DEFAULT_SEEDS = (42, 24, 12)
HIGH_MEMORY_LORA_BACKBONES = {"tipsv2", "pe-lang"}


@dataclass(frozen=True)
class GPU:
    index: str
    name: str
    memory_mb: int


@dataclass(frozen=True)
class Job:
    phase: str
    regime: str
    backbone: str
    seeds: tuple[int, ...]
    script: str
    minimum_memory_mb: int = 0

    @property
    def slug(self) -> str:
        seed_label = "-".join(map(str, self.seeds))
        raw = f"{self.phase}_{self.regime}_{self.backbone}_seed{seed_label}"
        return re.sub(r"[^a-zA-Z0-9_.-]+", "-", raw)

    def environment(self) -> dict[str, str]:
        values = {"BACKBONES": self.backbone}
        seed_text = " ".join(map(str, self.seeds))
        if self.regime in {"lora", "upperbound-lora"}:
            values["LORA_SEED"] = seed_text
        else:
            values["SEEDS"] = seed_text
        return values


def _tokens(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    value = os.environ.get(name, "").strip()
    return tuple(value.split()) if value else default


def _seed_tokens(name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(int(value) for value in _tokens(name, tuple(map(str, default))))


def online_frozen_enabled() -> bool:
    return os.environ.get("RUN_ONLINE_FROZEN", "0").strip().lower() in {"1", "true", "yes", "on"}


def build_jobs(
    backbones: tuple[str, ...],
    seeds: tuple[int, ...],
    lora_seed: int,
    include_online_frozen: bool = False,
) -> tuple[list[Job], list[Job]]:
    cache_jobs = [
        Job(
            "cache",
            "fz",
            backbone,
            seeds,
            "run_frozen.sh",
            40_000 if backbone == "pe-lang" else 0,
        )
        for backbone in backbones
    ]
    training_jobs: list[Job] = []
    for backbone in backbones:
        minimum_memory = 40_000 if backbone in HIGH_MEMORY_LORA_BACKBONES else 0
        training_jobs.append(
            Job("training", "lora", backbone, (lora_seed,), "run_lora.sh", minimum_memory)
        )
        training_jobs.append(
            Job("training", "upperbound-lora", backbone, (lora_seed,), "run_upperbound_lora.sh", minimum_memory)
        )
    for seed in seeds:
        for backbone in backbones:
            training_jobs.append(
                Job("training", "upperbound", backbone, (seed,), "run_upperbound.sh")
            )
            if include_online_frozen:
                training_jobs.append(
                    Job("training", "online-frozen", backbone, (seed,), "run_online_frozen.sh")
                )
    training_jobs.sort(
        key=lambda job: (
            -job.minimum_memory_mb,
            0 if job.regime in {"lora", "upperbound-lora"} else 1,
            backbones.index(job.backbone),
            seeds.index(job.seeds[0]) if job.seeds[0] in seeds else -1,
        )
    )
    return cache_jobs, training_jobs


def detect_gpus() -> list[GPU]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.check_output(command, text=True, stderr=subprocess.STDOUT)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return [GPU("cpu", "CPU fallback", 0)]

    gpus = []
    for line in output.splitlines():
        if not line.strip():
            continue
        index, name, memory = (part.strip() for part in line.split(",", maxsplit=2))
        gpus.append(GPU(index, name, int(memory)))

    requested = os.environ.get("MIL_GPU_IDS", "").strip()
    if not requested:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if visible and visible != "-1":
            requested = visible
    if requested:
        allowed = {value.strip() for value in requested.replace(" ", ",").split(",") if value.strip()}
        gpus = [gpu for gpu in gpus if gpu.index in allowed]
    if not gpus:
        raise RuntimeError("No GPUs remain after applying MIL_GPU_IDS/CUDA_VISIBLE_DEVICES.")
    return sorted(gpus, key=lambda gpu: (-gpu.memory_mb, gpu.index))


def _compatible(job: Job, gpu: GPU) -> bool:
    if gpu.index == "cpu":
        return job.minimum_memory_mb == 0
    return gpu.memory_mb >= job.minimum_memory_mb


def assigned_gpu(job: Job, gpus: list[GPU]) -> GPU:
    """Map a job to one compatible worker independently of completion timing."""
    compatible = sorted(
        (gpu for gpu in gpus if _compatible(job, gpu)),
        key=lambda gpu: gpu.index,
    )
    if not compatible:
        raise RuntimeError(f"No compatible worker for {job.slug}.")
    digest = hashlib.sha256(job.slug.encode("utf-8")).digest()
    return compatible[int.from_bytes(digest[:8], "big") % len(compatible)]


def _log_contains_oom(path: Path) -> bool:
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(0, size - 65_536))
        tail = handle.read().decode("utf-8", errors="replace").lower()
    return "out of memory" in tail or "cuda error: memory allocation" in tail


def run_phase(phase: str, jobs: list[Job], gpus: list[GPU], log_dir: Path) -> None:
    pending = list(jobs)
    running: dict[str, tuple[subprocess.Popen[str], Job, object, Path]] = {}
    failures: list[tuple[Job, int, Path]] = []
    oom_retries: dict[str, int] = {}
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{phase}] jobs={len(jobs)} workers={len(gpus)}", flush=True)

    impossible = [job for job in pending if not any(_compatible(job, gpu) for gpu in gpus)]
    if impossible:
        required = max(job.minimum_memory_mb for job in impossible)
        available = max(gpu.memory_mb for gpu in gpus)
        names = ", ".join(sorted({job.backbone for job in impossible}))
        raise RuntimeError(
            f"No detected GPU satisfies {required} MiB for: {names}. "
            f"Largest detected GPU has {available} MiB."
        )

    try:
        while pending or running:
            free_gpus = [gpu for gpu in gpus if gpu.index not in running]
            for gpu in free_gpus:
                job_index = next(
                    (
                        index
                        for index, job in enumerate(pending)
                        if assigned_gpu(job, gpus).index == gpu.index
                    ),
                    None,
                )
                if job_index is None:
                    continue
                job = pending.pop(job_index)
                log_path = log_dir / f"{job.slug}.log"
                log_handle = log_path.open("w", encoding="utf-8")
                environment = os.environ.copy()
                environment.update(job.environment())
                environment["PYTHONUNBUFFERED"] = "1"
                environment["MIL_ASSIGNED_GPU"] = gpu.index
                environment["CUDA_VISIBLE_DEVICES"] = "" if gpu.index == "cpu" else gpu.index
                command = ["bash", str(ROOT / "scripts" / job.script)]
                process = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    env=environment,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                running[gpu.index] = (process, job, log_handle, log_path)
                print(
                    f"[{phase}] start gpu={gpu.index} ({gpu.name}, {gpu.memory_mb} MiB) job={job.slug}",
                    flush=True,
                )

            if not running and pending:
                raise RuntimeError(f"Scheduler stalled with {len(pending)} pending jobs.")

            time.sleep(1.0)
            for gpu_index, (process, job, log_handle, log_path) in list(running.items()):
                return_code = process.poll()
                if return_code is None:
                    continue
                log_handle.close()
                del running[gpu_index]
                if return_code == 0:
                    print(f"[{phase}] done  gpu={gpu_index} job={job.slug}", flush=True)
                else:
                    current_gpu = next(gpu for gpu in gpus if gpu.index == gpu_index)
                    larger_gpus = [gpu for gpu in gpus if gpu.memory_mb > current_gpu.memory_mb]
                    retries = oom_retries.get(job.slug, 0)
                    if retries == 0 and larger_gpus and _log_contains_oom(log_path):
                        oom_retries[job.slug] = 1
                        pending.insert(
                            0,
                            replace(job, minimum_memory_mb=current_gpu.memory_mb + 1),
                        )
                        print(
                            f"[{phase}] retry job={job.slug} on a larger-memory GPU after OOM on gpu={gpu_index}",
                            flush=True,
                        )
                    else:
                        failures.append((job, return_code, log_path))
                        print(
                            f"[{phase}] FAIL  gpu={gpu_index} job={job.slug} log={log_path}",
                            flush=True,
                        )
    except BaseException:
        for process, _, log_handle, _ in running.values():
            process.terminate()
            process.wait()
            log_handle.close()
        raise

    if failures:
        details = "\n".join(
            f"- {job.slug}: exit={return_code}, log={log_path}"
            for job, return_code, log_path in failures
        )
        raise RuntimeError(f"{len(failures)} parallel jobs failed:\n{details}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Memory-aware multi-GPU MIL experiment scheduler.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    backbones = _tokens("BACKBONES", DEFAULT_BACKBONES)
    seeds = _seed_tokens("SEEDS", DEFAULT_SEEDS)
    if "LORA_SEED" not in os.environ:
        raise RuntimeError("LORA_SEED must be set by run_exp.sh for the one-seed LoRA policy.")
    lora_seed = int(os.environ["LORA_SEED"])
    include_online = online_frozen_enabled()
    gpus = detect_gpus()
    cache_jobs, training_jobs = build_jobs(backbones, seeds, lora_seed, include_online)

    print("Detected workers:", flush=True)
    for gpu in gpus:
        print(f"- gpu={gpu.index} name={gpu.name} memory={gpu.memory_mb} MiB", flush=True)
    print(
        f"Plan: cache_jobs={len(cache_jobs)} training_jobs={len(training_jobs)} "
        f"online_frozen={'on' if include_online else 'off'}",
        flush=True,
    )
    if args.dry_run:
        for job in cache_jobs + training_jobs:
            print(
                f"- {job.slug} minimum_memory={job.minimum_memory_mb} MiB",
                flush=True,
            )
        return

    log_dir = Path(os.environ.get("PARALLEL_LOG_DIR", ROOT / "logs" / "parallel"))
    run_phase("cache", cache_jobs, gpus, log_dir)
    run_phase("training", training_jobs, gpus, log_dir)
    print("All scheduled experiment jobs completed.", flush=True)


if __name__ == "__main__":
    main()
