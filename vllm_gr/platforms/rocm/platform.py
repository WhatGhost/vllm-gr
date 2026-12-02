# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""ROCm platform extensions for GR.

ROCm tensors report ``device.type == "cuda"`` and vLLM's ROCm platform exposes
HIP through the ``torch.cuda`` API, so the CUDA Worker, ModelRunners, Beam
attention wrapper and constraint kernels are shared. This class inherits the
native ``RocmPlatform`` for hardware methods and reuses the CUDA GR methods;
only discovery and runtime version validation differ. Attention resolves
through ``vllm.v1.attention.backends.fa_utils``, which selects the ROCm
FlashAttention implementation on this platform.
"""

from __future__ import annotations

from vllm.platforms.rocm import RocmPlatform

from ..compat import SUPPORTED_ROCM_VLLM_VERSION_RANGE, check_vllm_runtime_range
from ..cuda.platform import CudaGRPlatform
from ..interface import GRPlatform


class RocmGRPlatform(GRPlatform, RocmPlatform):
    native_platform_type = RocmPlatform
    backend_id = "rocm"
    beam_attention_layout = CudaGRPlatform.beam_attention_layout
    canonical_constraint_backend = CudaGRPlatform.canonical_constraint_backend
    default_use_v2_model_runner = CudaGRPlatform.default_use_v2_model_runner
    default_worker_decision = CudaGRPlatform.default_worker_decision
    supports_unconstrained = CudaGRPlatform.supports_unconstrained
    supports_dynamic_width = CudaGRPlatform.supports_dynamic_width

    # ROCm uses the CUDA-placement Worker, Runners, Beam primitives and graphs.
    get_gr_worker_cls = CudaGRPlatform.get_gr_worker_cls
    check_and_update_gr_config = CudaGRPlatform.check_and_update_gr_config
    get_attention_execution = CudaGRPlatform.get_attention_execution
    get_prefill_graph_runner_class = CudaGRPlatform.get_prefill_graph_runner_class

    def check_environment(self) -> dict[str, str]:
        report = check_vllm_runtime_range(SUPPORTED_ROCM_VLLM_VERSION_RANGE)
        report["platform"] = "rocm"
        return report
