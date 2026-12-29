import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name())
    print("BF16 supported:",
          torch.cuda.is_bf16_supported(including_emulation=False))
    
