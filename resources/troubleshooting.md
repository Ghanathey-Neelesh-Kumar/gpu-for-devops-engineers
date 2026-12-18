# GPU troubleshooting playbook

[← Series home](../README.md)

Start at the bottom of the stack rather than reinstalling everything.

```mermaid
flowchart TD
    A["Hardware visible?"] --> B["Host nvidia-smi works?"]
    B --> C["Container nvidia-smi works?"]
    C --> D["Driver, CUDA and architecture compatible?"]
    D --> E["Framework detects GPU?"]
    E --> F["Real GPU calculation succeeds?"]
```

Stop at the first failing layer and investigate it. For a native workload, skip the container check.

| Failure | Diagnostic | Possible fix |
|---|---|---|
| Hardware not visible | `lspci`, cloud instance type | Verify correct GPU instance or hardware attachment |
| nvidia-smi missing | `command -v nvidia-smi` | Install appropriate driver/tools or correct PATH |
| Driver not communicating | `lsmod \| grep nvidia`, kernel logs | Resolve kernel module, driver or Secure Boot issue; use documented maintenance |
| CUDA driver version insufficient | Driver version; app requirements | Choose a compatible runtime or update supported driver |
| libcuda.so.1 missing | Host driver; container visibility | Install host driver or fix GPU device exposure |
| No kernel image available | GPU compute capability; framework build targets | Use a build targeting the GPU or rebuild appropriately |
| Docker GPU capability error | Toolkit installed/configured? | Configure runtime and restart Docker during maintenance |
| PyTorch detects no GPU | Wheel CUDA build, GPU visibility | Install compatible GPU build, correct driver/device configuration |
| CUDA out of memory | Memory usage and allocation patterns | Reduce batch/model size, quantize where appropriate, or choose more memory |
| GPU utilization persistently low | Workload throughput, CPU/data pipeline, GPU metrics | Profile input pipeline, transfers, batching or scheduling |
| No space left on device | `df -h`, `docker system df` | Expand storage or remove only known unused lab artifacts |

A container nvidia-smi result is not a complete GPU test; run a CUDA kernel. An older toolkit may work with a newer driver, and minor-version compatibility has conditions. Consult the [official CUDA compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/).

## Operational habits

Keep the host driver, GPU architecture, container runtime and framework requirements documented. Test images on the same GPU class as production and monitor both performance and memory. Avoid indiscriminate driver downgrades or production Docker restarts.
