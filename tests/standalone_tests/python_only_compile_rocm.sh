#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# ROCm equivalent of python_only_compile.sh.
#
# Goal: verify that a user without any C/C++ compiler can install and import
# vLLM from a pre-built ROCm wheel (i.e., all HIP kernel .so files are already
# compiled into the wheel — no recompilation is triggered at install time).
#
# This differs from the CUDA version in one key way: there is no
# wheels.vllm.ai equivalent for ROCm, so we reinstall from the wheel that was
# baked into the test image at /opt/vllm-wheels/ during the Docker build
# (COPY --from=export_vllm /*.whl /opt/vllm-wheels/ in Dockerfile.rocm).

set -e

WHEEL_DIR="/opt/vllm-wheels"

echo "=== ROCm Python-only Installation Test ==="
echo "Verifies vLLM is installable and importable without a C++ compiler."
echo ""

# Confirm the wheel is present in the image
if ! ls "${WHEEL_DIR}"/*.whl &>/dev/null; then
    echo "ERROR: No wheel found at ${WHEEL_DIR}/*.whl"
    echo "The Dockerfile.rocm test stage must have COPY --from=export_vllm /*.whl /opt/vllm-wheels/"
    exit 1
fi

WHEEL_PATH=$(ls "${WHEEL_DIR}"/*.whl | head -1)
echo "Found wheel: ${WHEEL_PATH}"

cd /vllm-workspace/

# Restore the vllm source tree so __init__.py can be patched
# (same pattern as the CUDA python_only_compile.sh)
pip3 uninstall -y vllm
mv src/vllm ./vllm

# Sentinel: append a side-effect to __init__.py so we can verify the installed
# code actually ran (not a cached .pyc from the previous install)
echo 'import os; os.system("touch /tmp/rocm_python_only.file")' >> vllm/__init__.py

echo ""
echo "=== Removing C/C++ compilers ==="
apt-get remove --purge build-essential -y
apt-get autoremove -y
echo "Compilers removed. Verifying cc/g++ are gone:"
! command -v cc  && echo "  cc:  not found (expected)"
! command -v g++ && echo "  g++: not found (expected)"

echo ""
echo "=== Installing vLLM from pre-built wheel (no compiler) ==="
echo "Wheel: ${WHEEL_PATH}"
# --no-build-isolation + --no-deps: install exactly the wheel, no setup.py
# compilation triggered; HIP .so files are already inside the wheel.
pip3 install --no-build-isolation --no-deps "${WHEEL_PATH}"

echo ""
echo "=== Importing vLLM ==="
python3 -c 'import vllm; print(f"vLLM {vllm.__version__} imported successfully")'

# Verify our sentinel side-effect fired (confirms the patched __init__.py ran)
if [ ! -f /tmp/rocm_python_only.file ]; then
    echo "ERROR: sentinel file not created — python-only installation failed"
    exit 1
fi

echo ""
echo "=== ROCm Python-only Installation Test PASSED ==="
