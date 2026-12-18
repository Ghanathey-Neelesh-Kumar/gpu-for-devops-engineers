# GPU command cheat sheet

[← Series home](../README.md)

Run the commands in the appropriate host, container or Python environment.

| Command | Purpose |
|---|---|
| `lspci \| grep -i nvidia` | Discover PCI hardware on Linux |
| `nvidia-smi` | GPU health, driver, memory, utilization and processes |
| `nvidia-smi -L` | List visible NVIDIA GPUs |
| `nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv` | Compact metrics |
| `watch -n 1 nvidia-smi` | Refresh GPU table every second (Linux) |
| `nvcc --version` | Selected CUDA compiler version, if installed |
| `docker info` | Inspect Docker runtime |
| `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi` | Smoke-check GPU visibility in a compatible CUDA container |
| `python -c "import torch; print(torch.version.cuda)"` | PyTorch CUDA build |
| `python -c "import torch; print(torch.cuda.is_available())"` | Does PyTorch detect CUDA? |
| `python -c "import torch; print(torch.cuda.get_arch_list())"` | Architectures included in the CUDA build |
| `df -h` | Disk capacity |
| `docker system df` | Docker disk use |

Some Docker commands need sudo on the lab machine. Do not use destructive prune or termination commands against resources you have not identified.

## What to record before escalating an issue

- GPU type and compute capability
- Driver version and reported CUDA support
- Framework build and CUDA runtime version
- Container image tag/digest and GPU access configuration
- VRAM usage, exact error and a minimal reproducer
