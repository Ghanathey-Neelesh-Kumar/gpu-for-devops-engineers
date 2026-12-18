"""Verify GPU visibility AND execution; exits nonzero on failure."""
import sys

try:
    import torch
except ImportError:
    sys.exit("PyTorch is not installed. Follow the episode installation guide.")

print("PyTorch:", torch.__version__)
print("PyTorch CUDA build:", torch.version.cuda)
if not torch.cuda.is_available():
    sys.exit("FAIL: CUDA is not available. Check driver, GPU visibility and wheel.")

print("Device:", torch.cuda.get_device_name(0))
print("Compute capability:", torch.cuda.get_device_capability(0))
x = torch.ones((32, 32), device="cuda")
y = x @ x
torch.cuda.synchronize()
if not torch.all(y == 32).item():
    sys.exit("FAIL: unexpected matrix result")
print("PASS: GPU matrix multiplication verified")
