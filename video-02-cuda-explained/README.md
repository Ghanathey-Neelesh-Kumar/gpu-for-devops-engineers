# Video 02 — CUDA Explained for DevOps Engineers

[← Previous: GPU fundamentals](../video-01-gpu-fundamentals/README.md) | [Series home](../README.md) | [Next: AWS GPU lab →](../video-03-gpu-on-aws-ec2/README.md)

Video coming soon. Use these companion notes and examples to follow along.

## 1. What is CUDA?

CUDA (Compute Unified Device Architecture) is NVIDIA's platform and programming model for general-purpose GPU computing. A CUDA application typically runs host code on a CPU and launches a kernel on the GPU. Many GPU threads execute that kernel on different data elements.

```mermaid
flowchart LR
    A["Host CPU + RAM"] -->|"Copy inputs"| B["Device VRAM"]
    A -->|"Launch kernel"| C["GPU threads"]
    B --> C
    C -->|"Write results"| B
    B -->|"Copy result"| A
```

A kernel adding two vectors typically uses a global thread index such as `blockIdx.x * blockDim.x + threadIdx.x`. A bounds check handles the final partial block. See [vector-add.cu](vector-add.cu) for a complete runnable example.

## 2. The CUDA stack

```mermaid
flowchart TB
    A["Application"] --> F["PyTorch / TensorFlow"]
    F --> L["CUDA libraries and runtime"]
    L --> D["NVIDIA driver (host)"]
    D --> H["NVIDIA GPU"]
    T["CUDA Toolkit: nvcc, headers, developer tools"] -.->|"Build applications"| A
```

| Component | Purpose | Location |
|---|---|---|
| NVIDIA driver | Exposes GPU to the OS; driver API such as libcuda.so.1 | Host |
| CUDA Toolkit | Compiler, headers, runtime and development tools | Build environment, optional on host |
| CUDA runtime | Supports execution of compiled CUDA applications | Application environment |
| cuBLAS | Accelerated linear algebra | Application environment |
| cuDNN | Deep learning operations | Application environment |
| NCCL | Multi-GPU collective communication | Application environment |
| TensorRT | Optimized inference | Application environment |

## 3. Three CUDA versions, three meanings

| Command | Meaning |
|---|---|
| `nvidia-smi` | Driver version and highest CUDA version reported as supported |
| `nvcc --version` | Version of the compiler selected by PATH |
| `python -c "import torch; print(torch.version.cuda)"` | CUDA version associated with the installed PyTorch build (None for a CPU build) |

These values do not need to match exactly. The application's CUDA requirements must be supported by the host driver and hardware. NVIDIA supports backward compatibility and limited minor-version compatibility within major version families; features and PTX JIT may impose additional requirements. Check the [CUDA compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/) rather than relying only on the number shown in nvidia-smi.

Compute capability is a separate concern: T4 = 7.5, A100 = 8.0, A10G = 8.6, H100 = 9.0. A binary must support the target architecture through suitable compiled code or compatible PTX. A recent driver alone cannot make unsupported GPU architectures work.

## 4. CUDA in Docker

```mermaid
flowchart TB
    subgraph Container
        A["App + framework"] --> B["CUDA runtime / libraries"]
    end
    subgraph Host
        C["NVIDIA Container Toolkit"] --> D["NVIDIA driver"] --> E["GPU"]
    end
    B -->|"GPU devices + driver interfaces exposed at launch"| C
```

| CUDA image flavor | Use |
|---|---|
| base | Minimal CUDA runtime components |
| runtime | Additional runtime libraries |
| devel | Compiler, headers and development libraries |

For a ready-made CUDA-enabled PyTorch package, the host toolkit is usually unnecessary. Use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) to select a GPU build compatible with your driver and GPU.

### Lab A — GPU visibility inside Docker

Prerequisites: NVIDIA GPU, working driver, Docker, and configured NVIDIA Container Toolkit. See [Video 03](../video-03-gpu-on-aws-ec2/README.md) for installation.

```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

Use a compatible available tag if this example tag is no longer published or your driver requires another CUDA release. Seeing the GPU proves device visibility, not successful CUDA kernels.

### Lab B — Build and run a CUDA kernel

From this episode directory, build the [multi-stage Dockerfile](Dockerfile) and run it:

```bash
docker build -t cuda-vector-add:12.4.1 .
docker run --rm --gpus all cuda-vector-add:12.4.1
```

Expected output: `PASS: 1048576 vector elements verified`.

The build stage compiles the code with nvcc; the final stage contains the executable and runtime libraries, not the compiler. The example targets T4, A100, A10G and H100; it also embeds compute_75 PTX for compatible future architectures. Adjust the build targets/toolkit for other devices.

### Lab C — Check a framework

With a CUDA-enabled PyTorch installed:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
CUDA_VISIBLE_DEVICES=0 python -c "import torch; print(torch.cuda.device_count())"
```

CUDA_VISIBLE_DEVICES filters/reorders devices visible to the application; it is not a security isolation mechanism.

## 5. Good GPU CI/CD habits

- Pin CUDA image tags, dependencies and (for immutable deployments) image digests.
- Record toolkit/runtime version, required driver and supported architectures.
- Build in a devel image and copy artifacts to a smaller runtime image.
- Run a real CUDA kernel in GPU-enabled CI, not just a CPU build.
- Track driver versions across node groups; roll out and validate driver changes deliberately.

## 6. Troubleshooting

| Symptom | First check |
|---|---|
| CUDA driver version is insufficient | Driver and application's CUDA requirements |
| libcuda.so.1 missing | Host driver and container GPU exposure |
| no kernel image is available | GPU compute capability and binary build targets |
| Could not select device driver with capabilities gpu | NVIDIA Container Toolkit and Docker runtime |
| torch.cuda.is_available() returns False | GPU-enabled wheel, driver, device visibility |
| CUDA out of memory | Free VRAM and workload size |

Debug from hardware → driver → container runtime → libraries → framework → workload. See the [full troubleshooting guide](../resources/troubleshooting.md).

**Next:** [GPU Hands-On on AWS EC2](../video-03-gpu-on-aws-ec2/README.md).
