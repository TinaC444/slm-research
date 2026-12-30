import torch
import torch.nn as nn

device = "cuda"

model = nn.Sequential(
    nn.Conv2d(1, 5, kernel_size=3),  # (B, 5, 6, 6)
    nn.ReLU(),
    nn.Flatten(),                    # (B, 180)
    nn.Linear(180, 2)
).to(device)

X = torch.randn(16, 1, 8, 8, device=device)
y = torch.randint(0, 2, (16,), device=device)

optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()

for epoch in range(20):
    optimizer.zero_grad()

    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = model(X)
        loss = criterion(pred, y)

    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}: Loss = {loss.item():.4f}")

print("Device:", pred.device)
print("Precision:", pred.dtype)
print("Parameters:", sum(p.numel() for p in model.parameters()))


print(f"Allocated: {torch.cuda.memory_allocated() / 1024**2:.4f} MiB")
print(f"Reserved: {torch.cuda.memory_reserved() / 1024**2:.4f} MiB")
print(f"Peak: {torch.cuda.max_memory_allocated() / 1024**2:.4f} MiB")

input("Press Enter to exit...")