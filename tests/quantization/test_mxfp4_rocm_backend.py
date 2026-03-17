# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for MXFP4 backend selection on ROCm platforms."""

from unittest.mock import MagicMock, patch

import pytest

from vllm.model_executor.layers.quantization.mxfp4 import (
    Mxfp4Backend,
    get_mxfp4_backend,
    get_mxfp4_backend_with_lora,
)


class TestGetMxfp4BackendWithLoraROCm:
    """Test MXFP4 backend selection for LoRA on ROCm platforms."""

    @patch("vllm.model_executor.layers.quantization.mxfp4.current_platform")
    @patch("vllm.model_executor.layers.quantization.mxfp4.has_triton_kernels")
    def test_rocm_with_triton_kernels(
        self, mock_has_triton, mock_platform
    ):
        mock_platform.is_rocm.return_value = True
        mock_platform.is_cuda.return_value = False
        mock_has_triton.return_value = True

        result = get_mxfp4_backend_with_lora()
        assert result == Mxfp4Backend.TRITON

    @patch("vllm.model_executor.layers.quantization.mxfp4.current_platform")
    @patch("vllm.model_executor.layers.quantization.mxfp4.has_triton_kernels")
    def test_rocm_without_triton_kernels(
        self, mock_has_triton, mock_platform
    ):
        mock_platform.is_rocm.return_value = True
        mock_platform.is_cuda.return_value = False
        mock_has_triton.return_value = False

        result = get_mxfp4_backend_with_lora()
        assert result == Mxfp4Backend.NONE

    @patch("vllm.model_executor.layers.quantization.mxfp4.current_platform")
    @patch("vllm.model_executor.layers.quantization.mxfp4.has_triton_kernels")
    def test_non_cuda_non_rocm_returns_none(
        self, mock_has_triton, mock_platform
    ):
        mock_platform.is_rocm.return_value = False
        mock_platform.is_cuda.return_value = False

        result = get_mxfp4_backend_with_lora()
        assert result == Mxfp4Backend.NONE

    @patch("vllm.model_executor.layers.quantization.mxfp4.current_platform")
    @patch("vllm.model_executor.layers.quantization.mxfp4.has_triton_kernels")
    @patch("vllm.model_executor.layers.quantization.mxfp4.envs")
    def test_cuda_still_works_with_triton(
        self, mock_envs, mock_has_triton, mock_platform
    ):
        mock_platform.is_rocm.return_value = False
        mock_platform.is_cuda.return_value = True
        mock_has_triton.return_value = True
        mock_envs.VLLM_MXFP4_USE_MARLIN = False
        mock_platform.get_device_capability.return_value = MagicMock()
        mock_platform.get_device_capability.return_value.__ge__ = (
            lambda self, other: (9, 0) >= other
            if isinstance(other, tuple)
            else NotImplemented
        )
        mock_platform.get_device_capability.return_value.__lt__ = (
            lambda self, other: (9, 0) < other
            if isinstance(other, tuple)
            else NotImplemented
        )

        result = get_mxfp4_backend_with_lora()
        assert result == Mxfp4Backend.TRITON

    @patch("vllm.model_executor.layers.quantization.mxfp4.current_platform")
    @patch("vllm.model_executor.layers.quantization.mxfp4.has_triton_kernels")
    @patch("vllm.model_executor.layers.quantization.mxfp4.envs")
    def test_cuda_falls_back_to_marlin(
        self, mock_envs, mock_has_triton, mock_platform
    ):
        mock_platform.is_rocm.return_value = False
        mock_platform.is_cuda.return_value = True
        mock_has_triton.return_value = False
        mock_envs.VLLM_MXFP4_USE_MARLIN = True

        result = get_mxfp4_backend_with_lora()
        assert result == Mxfp4Backend.MARLIN


class TestGetMxfp4BackendROCm:
    """Test top-level MXFP4 backend selection with LoRA flag on ROCm."""

    @patch("vllm.model_executor.layers.quantization.mxfp4.current_platform")
    @patch("vllm.model_executor.layers.quantization.mxfp4.has_triton_kernels")
    def test_lora_enabled_rocm_uses_triton(
        self, mock_has_triton, mock_platform
    ):
        mock_platform.is_rocm.return_value = True
        mock_platform.is_cuda.return_value = False
        mock_has_triton.return_value = True

        result = get_mxfp4_backend(with_lora_support=True)
        assert result == Mxfp4Backend.TRITON

    @patch("vllm.model_executor.layers.quantization.mxfp4.current_platform")
    @patch("vllm.model_executor.layers.quantization.mxfp4.has_triton_kernels")
    def test_lora_disabled_rocm_without_aiter_uses_triton(
        self, mock_has_triton, mock_platform
    ):
        mock_platform.is_rocm.return_value = True
        mock_platform.is_cuda.return_value = False
        mock_has_triton.return_value = True

        with patch(
            "vllm.model_executor.layers.quantization.mxfp4.rocm_aiter_ops"
        ) as mock_aiter:
            mock_aiter.is_enabled.return_value = False
            result = get_mxfp4_backend(with_lora_support=False)
            assert result == Mxfp4Backend.TRITON


class TestROCmDeviceIdNameMap:
    """Test that MI350X/MI355X device IDs are properly mapped."""

    def test_mi350x_device_id(self):
        from vllm.platforms.rocm import _ROCM_DEVICE_ID_NAME_MAP

        assert "0x75a0" in _ROCM_DEVICE_ID_NAME_MAP
        assert _ROCM_DEVICE_ID_NAME_MAP["0x75a0"] == "AMD_Instinct_MI350X"

    def test_mi355x_device_id(self):
        from vllm.platforms.rocm import _ROCM_DEVICE_ID_NAME_MAP

        assert "0x75a3" in _ROCM_DEVICE_ID_NAME_MAP
        assert _ROCM_DEVICE_ID_NAME_MAP["0x75a3"] == "AMD_Instinct_MI355X"

    def test_existing_mi300x_unchanged(self):
        from vllm.platforms.rocm import _ROCM_DEVICE_ID_NAME_MAP

        assert _ROCM_DEVICE_ID_NAME_MAP["0x74a1"] == "AMD_Instinct_MI300X"

    def test_existing_mi325x_unchanged(self):
        from vllm.platforms.rocm import _ROCM_DEVICE_ID_NAME_MAP

        assert _ROCM_DEVICE_ID_NAME_MAP["0x74a5"] == "AMD_Instinct_MI325X"


class TestGfx950CapabilityParsing:
    """Test that gfx950 arch string is correctly parsed."""

    def test_gfx950_capability(self):
        from vllm.platforms.rocm import _capability_from_gcn_arch

        result = _capability_from_gcn_arch("gfx950")
        assert result == (9, 5)

    def test_gfx942_capability(self):
        from vllm.platforms.rocm import _capability_from_gcn_arch

        result = _capability_from_gcn_arch("gfx942")
        assert result == (9, 4)
