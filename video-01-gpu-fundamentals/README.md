# Video 01 — What is a GPU? Why AI Needs GPUs

[← Series home](../README.md) | [Watch the video](https://youtu.be/9U29Zfk22sw) | [Next: CUDA →](../video-02-cuda-explained/README.md)

## 1. What is a GPU?

A Graphics Processing Unit (GPU) is a processor originally designed for graphics. Modern GPUs also accelerate general-purpose computations by performing many similar operations concurrently. A CPU prioritizes flexible control flow and low-latency work; a GPU prioritizes throughput across many data elements.

Think of painting a million identical tiles: a few highly skilled painters handle varied jobs well (CPU); a large team works on many tiles in parallel (GPU). Core counts are not directly comparable across CPU and GPU designs.

| CPU | GPU |
|---|---|
| Fewer, complex cores | Many simpler execution units |
| Good for branching, orchestration, OS and web services | Good for large parallel numerical workloads |
| System RAM | Dedicated VRAM on discrete cards; integrated devices may share RAM |
| Optimized for latency and flexibility | Optimized for throughput |

## 2. CPU and GPU relationship

```mermaid
flowchart LR
    A["CPU / application"] --> B["System RAM"]
    B -->|"Transfer data"| C["GPU memory (VRAM)"]
    C --> D["Parallel GPU computation"]
    D --> C
    C -->|"Return result when needed"| B
```

The CPU typically prepares the work and launches GPU kernels. Moving data between host and device can be expensive, particularly for small operations. Keeping data on the GPU between operations often improves efficiency.

## 3. Why AI needs GPUs

Training and inference rely heavily on matrix and tensor operations. Many computations can execute independently, which lets GPUs accelerate them using parallel execution and specialized hardware such as Tensor Cores on supported NVIDIA devices.

Four factors made GPUs widely accessible:

- **Hardware:** massively parallel compute and high memory bandwidth.
- **Software:** CUDA and accelerated libraries, integrated into frameworks such as PyTorch and TensorFlow.
- **AI:** large models require substantial numerical computation.
- **Cloud:** rent accelerators instead of purchasing dedicated servers.

Not every AI task benefits from GPUs. Small, latency-sensitive or memory-bound workloads may be better served by CPUs. Benchmark your actual workload.

## 4. What is VRAM?

VRAM is the dedicated memory of a discrete GPU. It stores model weights, intermediate results and working buffers. Capacity determines what fits; bandwidth influences how quickly data can feed compute units.

A useful lower-bound estimate:

| Model weights | FP32 (4 bytes/parameter) | FP16/BF16 (2 bytes/parameter) |
|---|---:|---:|
| 1 billion parameters | 4 GB | 2 GB |
| 7 billion parameters | 28 GB | 14 GB |

These values use decimal GB and cover weights only. Inference may also need KV cache, activation buffers and framework overhead; training typically needs additional gradient and optimizer memory. Quantization, CPU offload and multi-GPU sharding can allow a model larger than a single GPU's memory, with performance and complexity trade-offs.

## 5. GPU types

| Category | Typical use |
|---|---|
| Integrated | Everyday graphics; shared memory |
| Discrete gaming | Games and local compute experiments |
| Discrete workstation | CAD, media, professional workloads |
| Data center | AI training, inference and HPC; often large VRAM and high-speed interconnects |

Examples of NVIDIA hardware:

| GPU | Architecture | Compute capability | Example role |
|---|---|---:|---|
| T4 | Turing | 7.5 | Inference and small experiments |
| A100 | Ampere | 8.0 | Training and fine-tuning |
| A10G | Ampere | 8.6 | Inference and graphics |
| H100 | Hopper | 9.0 | Large-scale training and inference |

Compute capability describes architectural features available to compiled CUDA code, not the CUDA Toolkit version or a direct measure of speed. See [NVIDIA GPU compute capabilities](https://developer.nvidia.com/cuda-gpus).

NVIDIA CUDA is one ecosystem. AMD offers ROCm; Google offers TPUs, specialized accelerators with a different software stack.

## 6. What DevOps engineers need to know

- Provision suitable hardware and install compatible host drivers.
- Schedule workloads that fit available GPU memory.
- Keep CUDA libraries and drivers compatible; track GPU architecture support.
- Monitor utilization, memory usage, power and workload throughput.
- Right-size instances, avoid idle resources, and plan scaling carefully.

## 7. Optional local inspection

If you have an NVIDIA GPU and its driver installed (Linux or Windows):

```bash
nvidia-smi
nvidia-smi -L
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu --format=csv
```

Interpret the reported GPU name, driver, memory and utilization. The CUDA version in the heading reports driver support, not the installed toolkit. A missing `nvidia-smi` may mean a driver/tool or PATH problem; it does not by itself prove that hardware is absent.

## Check your understanding

1. Why does a GPU handle large matrix multiplications well?
2. Why may a GPU with 16 GiB VRAM fail to run a model whose weights occupy 14 GB?
3. Why is a CPU still required in a typical GPU server?
4. Does a higher core count automatically imply higher performance?
5. What information would you request before provisioning a GPU for an ML team?

**Next:** [CUDA Explained for DevOps Engineers](../video-02-cuda-explained/README.md).
