# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Contracts for the built-in ROCm GR platform."""

from typing import Any

import pytest

from tests.helpers.native_platform import native_platform
from vllm_gr.platforms import compat

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _rocm() -> Any:
    from vllm_gr.platforms.rocm.platform import RocmGRPlatform

    return RocmGRPlatform


def test_rocm_probe_matches_only_the_native_rocm_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.platforms

    from vllm_gr.platforms import cuda_platform_plugin, rocm_platform_plugin

    path = "vllm_gr.platforms.rocm.platform.RocmGRPlatform"
    monkeypatch.setattr(vllm.platforms, "current_platform", native_platform("ROCM", "cuda"))
    assert rocm_platform_plugin() == path
    assert cuda_platform_plugin() is None
    monkeypatch.setattr(vllm.platforms, "current_platform", native_platform("CUDA", "cuda"))
    assert rocm_platform_plugin() is None
    assert cuda_platform_plugin() is not None


def test_rocm_probe_ignores_platforms_without_is_rocm(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import vllm.platforms

    from vllm_gr.platforms import rocm_platform_plugin

    monkeypatch.setattr(
        vllm.platforms,
        "current_platform",
        SimpleNamespace(device_type="cuda", is_cuda=lambda: True),
    )
    assert rocm_platform_plugin() is None


def test_rocm_is_a_builtin_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.platforms

    from vllm_gr.platforms import get_current_gr_platform

    monkeypatch.setattr(vllm.platforms, "current_platform", native_platform("ROCM", "cuda"))
    selected = get_current_gr_platform()
    assert type(selected) is _rocm()
    assert selected.backend_id == "rocm"


def test_rocm_reuses_the_cuda_gr_execution_paths() -> None:
    from vllm_gr.platforms.cuda.platform import CudaGRPlatform

    rocm = _rocm()()
    assert rocm.get_gr_worker_cls() == CudaGRPlatform().get_gr_worker_cls()
    assert rocm.canonical_constraint_backend == "cuda"
    assert rocm.get_attention_execution().__name__.endswith("beam_attn_gpu")


@pytest.mark.parametrize(  # type: ignore[misc]
    ("installed", "accepted"),
    [
        ("0.30.0rc2+rocm101", True),
        ("0.30.0", True),
        ("0.30.0rc1", False),
        ("0.29.0", False),
        ("0.30.1", False),
    ],
)
def test_rocm_environment_check_accepts_rc2_and_release(
    monkeypatch: pytest.MonkeyPatch, installed: str, accepted: bool
) -> None:
    monkeypatch.setattr(compat, "installed_version", lambda name: installed)
    platform = _rocm()()
    if accepted:
        assert platform.check_environment() == {"vllm": installed, "platform": "rocm"}
    else:
        with pytest.raises(RuntimeError, match="Unsupported vllm version"):
            platform.check_environment()
