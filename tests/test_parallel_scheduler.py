from __future__ import annotations

from scripts import run_parallel
from scripts.run_parallel import GPU, _log_contains_oom, assigned_gpu, build_jobs


BACKBONES = ("eupe_vitb16", "dinov3", "tipsv2", "pe-core", "pe-lang", "clip", "siglip")
SEEDS = (42, 24, 12)


def test_default_plan_disables_online_frozen() -> None:
    frozen, training = build_jobs(BACKBONES, SEEDS, lora_seed=42)

    assert len(frozen) == 7
    assert len(training) == 35
    assert {job.regime for job in training} == {"lora", "upperbound", "upperbound-lora"}
    assert all(job.seeds == (42,) for job in training if "lora" in job.regime)
    assert all(job.seeds == SEEDS for job in frozen)
    assert next(job for job in frozen if job.backbone == "pe-lang").minimum_memory_mb == 40_000


def test_high_memory_lora_jobs_are_marked_for_ada_class_gpus() -> None:
    _, training = build_jobs(BACKBONES, SEEDS, lora_seed=42)
    high_memory = [job for job in training if job.minimum_memory_mb >= 40_000]

    assert len(high_memory) == 4
    assert {job.backbone for job in high_memory} == {"tipsv2", "pe-lang"}
    assert {job.regime for job in high_memory} == {"lora", "upperbound-lora"}


def test_online_frozen_can_be_explicitly_enabled() -> None:
    _, training = build_jobs(BACKBONES, SEEDS, lora_seed=42, include_online_frozen=True)

    assert len(training) == 56
    assert sum(job.regime == "online-frozen" for job in training) == 21


def test_detects_two_ada_and_one_3090_in_memory_order(monkeypatch) -> None:
    output = "\n".join(
        [
            "0, NVIDIA RTX 6000 Ada Generation, 49140",
            "1, NVIDIA RTX 6000 Ada Generation, 49140",
            "2, NVIDIA GeForce RTX 3090, 24576",
        ]
    )
    monkeypatch.setattr(run_parallel.subprocess, "check_output", lambda *args, **kwargs: output)
    monkeypatch.delenv("MIL_GPU_IDS", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    gpus = run_parallel.detect_gpus()

    assert gpus == [
        GPU("0", "NVIDIA RTX 6000 Ada Generation", 49140),
        GPU("1", "NVIDIA RTX 6000 Ada Generation", 49140),
        GPU("2", "NVIDIA GeForce RTX 3090", 24576),
    ]


def test_high_memory_lora_is_eligible_only_on_ada_class_memory() -> None:
    _, training = build_jobs(BACKBONES, SEEDS, lora_seed=42)
    job = next(item for item in training if item.minimum_memory_mb == 40_000)

    assert run_parallel._compatible(job, GPU("0", "RTX 6000 Ada", 49140))
    assert not run_parallel._compatible(job, GPU("2", "RTX 3090", 24576))


def test_job_gpu_assignment_is_stable_and_order_independent() -> None:
    gpus = [
        GPU("2", "RTX 3090", 24576),
        GPU("0", "RTX 6000 Ada", 49140),
        GPU("1", "RTX 6000 Ada", 49140),
    ]
    frozen, training = build_jobs(BACKBONES, SEEDS, lora_seed=42)
    for job in frozen + training:
        first = assigned_gpu(job, gpus)
        second = assigned_gpu(job, list(reversed(gpus)))
        assert first == second
        assert run_parallel._compatible(job, first)


def test_detects_cuda_oom_from_log_tail(tmp_path) -> None:
    log = tmp_path / "job.log"
    log.write_text("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB", encoding="utf-8")

    assert _log_contains_oom(log)
