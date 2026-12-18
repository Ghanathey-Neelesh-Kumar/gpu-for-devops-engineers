# 🚀 GPU for DevOps Engineers

A practical, beginner-friendly journey into **GPU infrastructure for DevOps, SRE, Cloud and MLOps engineers**.

This repository accompanies my GPU YouTube tutorial series. We start with GPU fundamentals, understand the NVIDIA CUDA software stack, and then build and troubleshoot a working GPU machine on AWS from scratch.

No prior GPU programming or machine learning experience is required.

## 📚 Tutorial Series

| Video | Topic | Resources |
|---|---|---|
| 01 | What is a GPU? Why AI Needs GPUs — GPU Explained for DevOps Engineers | [Notes and resources](video-01-gpu-fundamentals/README.md) · [Watch on YouTube](https://youtu.be/9U29Zfk22sw) |
| 02 | CUDA Explained for DevOps Engineers — Drivers, Toolkits, Containers and Common Errors | [Notes, CUDA example and Dockerfile](video-02-cuda-explained/README.md) · Video coming soon |
| 03 | GPU Hands-On on AWS EC2 — From Empty Instance to Working GPU | [Step-by-step lab and scripts](video-03-gpu-on-aws-ec2/README.md) · Video coming soon |

YouTube links for episodes 02 and 03 will be added after publication.

## 🎯 Learning Objectives

By following this series, you will learn how to:

- Explain CPU vs GPU, parallel processing, VRAM, GPU architectures and why AI benefits from acceleration.
- Choose GPU resources based on workload, memory requirements, compatibility and cost.
- Understand NVIDIA drivers, CUDA Toolkit, libraries and frameworks.
- Distinguish the CUDA versions reported by the driver, compiler and framework.
- Build GPU-enabled containers using a multi-stage Dockerfile.
- Provision an EC2 GPU instance, install drivers and configure NVIDIA Container Toolkit.
- Validate a real PyTorch workload, monitor GPU utilization and memory, and troubleshoot failures systematically.
- Clean up AWS resources and avoid unnecessary GPU charges.

## 🛠️ Technology Stack

- NVIDIA GPUs, CUDA, NVIDIA drivers and NVIDIA Container Toolkit
- Linux (Ubuntu), Docker and Python
- PyTorch
- AWS EC2 and Amazon EBS
- GPU monitoring with `nvidia-smi`

## 🏗️ Repository Structure

```text
video-01-gpu-fundamentals/
  README.md
video-02-cuda-explained/
  README.md
  vector-add.cu
  Dockerfile
video-03-gpu-on-aws-ec2/
  README.md
  gpu-smoke-test.py
  load.py
resources/
  gpu-cheat-sheet.md
  troubleshooting.md
  official-documentation.md
```

## 🚀 Getting Started

```bash
git clone https://github.com/Ghanathey-Neelesh-Kumar/gpu-for-devops-engineers.git
cd gpu-for-devops-engineers
```

Start with [Video 01](video-01-gpu-fundamentals/README.md) and follow the tutorials sequentially. Each episode has its own notes, diagrams, examples, commands and learning checkpoints.

- No GPU is required to study the fundamentals.
- A supported NVIDIA GPU and compatible driver are required for GPU execution.
- The hands-on cloud lab uses a disposable Ubuntu EC2 GPU instance. **It incurs AWS charges**; check regional prices and quotas, and follow the cleanup steps.
- Never commit AWS credentials, private keys or real secrets. Example commands are for learning; validate hardware, software and security requirements before using them in production.

## 📖 Quick References

- [GPU command cheat sheet](resources/gpu-cheat-sheet.md)
- [GPU troubleshooting guide](resources/troubleshooting.md)
- [Official documentation](resources/official-documentation.md)

## 👨‍💻 Author

**Neelesh Ghanathey**

If you find these tutorials useful, please ⭐ star this repository and subscribe to the YouTube channel for upcoming episodes.

Happy Learning! 🚀
