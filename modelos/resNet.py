import os
import time
import urllib.request
import tarfile
import psutil
import pynvml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


from ResNet import ResNet50

if not os.path.exists("./imagenette2-320"):
    print("Descargando Imagenette (.jpg reales)...")
    url = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
    urllib.request.urlretrieve(url, "imagenette2-320.tgz")
    with tarfile.open("imagenette2-320.tgz", "r:gz") as tar:
        tar.extractall()


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(0)


transform_train = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

transform_val = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


trainset = datasets.ImageFolder(root="./imagenette2-320/train", transform=transform_train)
valset = datasets.ImageFolder(root="./imagenette2-320/val", transform=transform_val)

trainloader = DataLoader(trainset, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
valloader = DataLoader(valset, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)


net = ResNet50(num_classes=len(trainset.classes)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
scaler = torch.amp.GradScaler("cuda")


EPOCHS = 5
for epoch in range(1, EPOCHS + 1):
    net.train()
    t_disk_cpu, t_pcie, t_gpu = 0.0, 0.0, 0.0
    cpu_usages, pcie_rx_list = [], []
    
    psutil.cpu_percent(interval=None)
    t_epoch_start = time.perf_counter()
    t_step_end = time.perf_counter()

    for inputs, labels in trainloader:
        # Métrica 1: Tiempo leyendo el .jpg del disco y decodificándolo en CPU
        t_disk_cpu += time.perf_counter() - t_step_end
        cpu_usages.append(psutil.cpu_percent(interval=None))

        # Métrica 2: Transferencia por bus PCIe hacia la GPU
        t0 = time.perf_counter()
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        torch.cuda.synchronize()
        t_pcie += time.perf_counter() - t0
        
        try:
            pcie_rx_list.append(pynvml.nvmlDeviceGetPcieThroughput(handle, 0))
        except Exception:
            pass

        # Métrica 3: Tiempo de cálculo en GPU (Forward + Backward + Update)
        t1 = time.perf_counter()
        optimizer.zero_grad()
        with torch.amp.autocast("cuda"):
            outputs = net(inputs)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        t_gpu += time.perf_counter() - t1

        t_step_end = time.perf_counter()

    total_epoch_time = time.perf_counter() - t_epoch_start

    # Métrica 4: Evaluación real (Top-1 Accuracy) en validación con net.eval()
    net.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in valloader:
            images, labels = images.to(device), labels.to(device)
            with torch.amp.autocast("cuda"):
                outputs = net(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_acc = 100.0 * correct / total
    avg_cpu = sum(cpu_usages) / len(cpu_usages)
    avg_pcie_rx = sum(pcie_rx_list) / len(pcie_rx_list) if pcie_rx_list else 0

    print(f"Época [{epoch}/{EPOCHS}] | Total: {total_epoch_time:.2f}s | "
          f"Disco/CPU: {t_disk_cpu:.2f}s | PCIe: {t_pcie:.2f}s ({avg_pcie_rx:.0f} KB/s) | "
          f"GPU: {t_gpu:.2f}s | CPU: {avg_cpu:.1f}% | Val Top-1: {val_acc:.2f}%")