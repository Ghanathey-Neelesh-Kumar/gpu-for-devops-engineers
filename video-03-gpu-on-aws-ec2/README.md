# Video 03 — GPU Hands-On on AWS EC2

[← Previous: CUDA](../video-02-cuda-explained/README.md) | [Series home](../README.md)

Video coming soon. This lab takes a plain Ubuntu EC2 GPU instance from empty to a working CUDA container and PyTorch workload.

> **Cost and safety:** AWS GPU instances are billed. Check [EC2 pricing](https://aws.amazon.com/ec2/pricing/on-demand/), EBS storage, public IPv4 charges and your region before launching. Use a disposable learning instance, set a budget alert, and complete cleanup. Budget alerts do not automatically stop spending.

## Lab architecture

```mermaid
flowchart TB
    A["Your laptop / SSH"] --> B["EC2: Ubuntu 22.04"]
    B --> C["NVIDIA driver"]
    C --> D["Tesla T4 GPU"]
    B --> E["Docker + NVIDIA Container Toolkit"]
    E --> F["CUDA container"]
    B --> G["Python venv + PyTorch"]
    F --> C
    G --> C
```

## 1. Launch a GPU instance

Prerequisites: AWS account, permission to launch EC2, SSH key and regional quota.

- In Service Quotas → EC2, check **Running On-Demand G and VT instances**. A g4dn.xlarge uses 4 vCPUs of that quota. Request an increase if required; availability can vary by region/AZ.
- In EC2, choose Launch instance.
- Name: `gpu-lab`; AMI: Ubuntu Server 22.04 LTS, x86_64; instance type: `g4dn.xlarge` (one NVIDIA T4 with 16 GB nominal GPU memory, 4 vCPU, 16 GiB RAM).
- Select your private key pair. Restrict inbound SSH (TCP/22) to your own public IP (/32 for IPv4). Do not allow SSH from everywhere.
- Use a 100 GiB gp3 root EBS volume for drivers, images and Python packages. Verify Delete on termination.
- Launch and wait for status checks. Record the instance ID and region.

Connect from your terminal (replace the example hostname; keep the PEM file private):

```bash
chmod 400 my-key.pem
ssh -i my-key.pem ubuntu@YOUR_PUBLIC_DNS
```

## 2. Hardware and NVIDIA driver

On the disposable instance:

```bash
sudo apt update
sudo apt install -y pciutils ubuntu-drivers-common
lspci | grep -i nvidia
nvidia-smi
```

A plain AMI may show NVIDIA PCI hardware but `nvidia-smi: command not found`. Install an appropriate supported driver. For the Ubuntu demonstration:

```bash
ubuntu-drivers devices
sudo ubuntu-drivers install
sudo reboot
```

Reconnect after boot and run:

```bash
nvidia-smi
```

Look for the GPU model, driver version, reported CUDA support, memory and utilization. Make sure the driver is compatible with both T4 and your chosen workload. If automatic installation fails or chooses an inappropriate package, use the [AWS NVIDIA driver guide](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/install-nvidia-driver.html) for your instance and kernel. Check Secure Boot and kernel module logs if the GPU is present but the driver fails.

## 3. Compare CUDA versions

```bash
nvidia-smi
nvcc --version
```

On a driver-only system, nvcc may be missing. For an optional comparison demonstration:

```bash
sudo apt install -y nvidia-cuda-toolkit
nvcc --version
nvidia-smi
```

Ubuntu's repository may contain an older toolkit. Review apt's package/dependency plan; avoid changing the working driver unintentionally. The full toolkit is not needed for the Docker/PyTorch runtime demonstrations. For production builds, choose a version explicitly and consult [NVIDIA installation documentation](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/).

## 4. Run a GPU-enabled container

Install Docker on the fresh lab instance:

```bash
sudo apt install -y docker.io curl gpg
sudo systemctl enable --now docker
sudo docker version
```

Before configuring GPU support, try the following. It may fail with a GPU capability selection error; a preconfigured AMI may already pass.

```bash
sudo docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

Install the NVIDIA Container Toolkit using the [official apt instructions](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html). Review the current instructions and signing key first. Example for Ubuntu:

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt update
sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Restarting Docker can interrupt containers; do this only on the disposable lab, or coordinate production maintenance. Commands use sudo rather than granting Docker group membership (which is effectively root-level access).

Repeat the test:

```bash
sudo docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

The container should show the same T4 device. If tag or compatibility errors occur, check the available image tags and driver requirements. For an actual CUDA computation, optionally build [episode 02's vector-add example](../video-02-cuda-explained/README.md#lab-b--build-and-run-a-cuda-kernel).

## 5. PyTorch on the GPU

Clone this repository on the instance and enter the episode directory.

```bash
sudo apt install -y git python3-venv python3-pip
git clone https://github.com/Ghanathey-Neelesh-Kumar/gpu-for-devops-engineers.git
cd gpu-for-devops-engineers/video-03-gpu-on-aws-ec2
python3 -m venv gpu-env
source gpu-env/bin/activate
python -m pip install --upgrade pip
```

Visit the [PyTorch installation selector](https://pytorch.org/get-started/locally/) and install a CUDA-enabled PyTorch version compatible with T4 (sm_75), your Python and host driver. For example, the historical PyTorch 2.5.1 CUDA 12.4 wheel is useful for this CUDA 12.4 learning environment, if supported by your driver and Python:

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python gpu-smoke-test.py
```

Use a maintained patched release for actual projects. A CUDA-enabled wheel includes the required runtime dependencies but still needs a host driver. The smoke test verifies both GPU detection and a real GPU computation.

### Watch the GPU work

In a second SSH terminal:

```bash
watch -n 1 nvidia-smi
```

In your activated environment:

```bash
python load.py --size 8192 --iterations 200
```

Observe utilization and memory change. An idle workload may finish too quickly for the monitor to catch; adjust iterations moderately on your own lab machine. Low utilization can also be normal during data loading, CPU processing or communication. Profile before assuming the GPU is wasted.

## 6. Controlled troubleshooting

- Compare the GPU on the host and inside Docker.
- Compare driver support, compiler version, and PyTorch build version.
- To demonstrate a version mismatch, select an available image whose requirements are not met by your existing driver. A higher minor CUDA tag alone does not guarantee failure due to compatibility rules. Do not intentionally downgrade or break the host driver.
- If the image requires a newer driver, use a supported image or plan a driver upgrade after reviewing documentation.

| Symptom | Likely layer |
|---|---|
| PCI device absent | EC2 instance type / attached hardware |
| nvidia-smi fails | Host driver / kernel |
| Docker GPU request fails | Container Toolkit / runtime configuration |
| Container CUDA requirement error | Driver/image compatibility |
| PyTorch reports False | Framework build or device visibility |
| Out of memory | Workload / VRAM demand |

In production, a supported AWS Deep Learning AMI may have the driver and libraries preinstalled. Check the AMI release notes; do not assume every component is installed.

## 7. Clean up (mandatory)

1. Stop the test process and save any lab files you need.
2. Open EC2 in the same region. Confirm the **gpu-lab** instance ID and select Instance state → Terminate (delete) instance. Termination is irreversible.
3. Verify the instance is terminated. Check attached and leftover EBS volumes; delete only unused volumes created for this lab. Volumes without Delete on termination persist and incur charges.
4. Check for lab-created snapshots, allocated Elastic IPs and other billed resources; remove only those you no longer need.
5. Verify billing and your budget. Stopping compute alone does not remove all charges.

[EC2 termination documentation](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/terminating-instances.html)

## Success checklist

- [ ] Host recognizes the NVIDIA GPU.
- [ ] Driver works with nvidia-smi.
- [ ] I can explain the driver, compiler and PyTorch CUDA versions.
- [ ] Docker exposes GPU devices.
- [ ] PyTorch successfully executes a GPU operation.
- [ ] I observed memory and utilization while work was running.
- [ ] All lab resources are cleaned up.

For troubleshooting, see the [GPU troubleshooting guide](../resources/troubleshooting.md).
