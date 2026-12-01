import os
import csv
import time
import urllib.request
import tarfile
import psutil
import pynvml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
from torchvision import datasets, transforms

# =====================================================================
# 1. CONFIGURACIÓN DEL EXPERIMENTO (TEIDE - GPU 1)
# =====================================================================
DATASET = "food101"       # "imagenette" o "food101"
GPU_ID = 1                # GPU RTX 3090 reservada en Teide
EPOCHS = 5
BATCH_SIZE = 64
NUM_WORKERS = 2

USER_DATA_DIR = "/data/julsegqui"
RESULTS_DIR = "resultados"
os.makedirs(USER_DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Inicializar GPU y monitorización NVML
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(GPU_ID)
gpu_name = torch.cuda.get_device_name(0)

# =====================================================================
# 2. TRANSFORMACIONES Y CARGA DE DATASETS EN /data
# =====================================================================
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

if DATASET == "imagenette":
    data_dir = os.path.join(USER_DATA_DIR, "imagenette2-320")
    tgz_path = os.path.join(USER_DATA_DIR, "imagenette2-320.tgz")
    if not os.path.exists(data_dir):
        print("Descargando Imagenette (.jpg reales) en /data/julsegqui...")
        url = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
        urllib.request.urlretrieve(url, tgz_path)
        with tarfile.open(tgz_path, "r:gz") as tar:
            tar.extractall(path=USER_DATA_DIR)
    trainset = datasets.ImageFolder(root=os.path.join(data_dir, "train"), transform=transform_train)
    valset = datasets.ImageFolder(root=os.path.join(data_dir, "val"), transform=transform_val)
    num_classes = len(trainset.classes)

elif DATASET == "food101":
    food_root = os.path.join(USER_DATA_DIR, "food101_data")
    print("Verificando/Descargando Food-101 (~5 GB) en /data/julsegqui...")
    trainset = datasets.Food101(root=food_root, split="train", download=True, transform=transform_train)
    valset = datasets.Food101(root=food_root, split="test", download=True, transform=transform_val)
    num_classes = 101

else:
    raise ValueError("DATASET debe ser 'imagenette' o 'food101'")

trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
valloader = DataLoader(valset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

# =====================================================================
# 3. MODELO, OPTIMIZADOR Y ARCHIVO CSV DE SALIDA
# =====================================================================
net = torchvision.models.resnet50(weights=None, num_classes=num_classes).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
scaler = torch.amp.GradScaler("cuda")

timestamp = time.strftime("%Y%m%d_%H%M%S")
csv_path = os.path.join(RESULTS_DIR, f"baseline_{DATASET}_teide_{timestamp}.csv")
weights_path = os.path.join(RESULTS_DIR, f"resnet50_baseline_{DATASET}_{timestamp}.pth")

with open(csv_path, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "dataset", "gpu", "epoca", "total_s", "throughput_img_s",
        "disco_cpu_s", "pcie_s", "pcie_rx_kbps", "gpu_compute_s",
        "cpu_pct", "train_loss", "val_top1_acc"
    ])

print(f"\n=== BASELINE FASE 1 | Dataset: {DATASET.upper()} ({len(trainset)} train / {len(valset)} val) ===")
print(f"Hardware: {gpu_name} (GPU física {GPU_ID}) | Guardando métricas en: {csv_path}\n")

# =====================================================================
# 4. BUCLE DE ENTRENAMIENTO Y EVALUACIÓN
# =====================================================================
for epoch in range(1, EPOCHS + 1):
    net.train()
    t_disk_cpu, t_pcie, t_gpu = 0.0, 0.0, 0.0
    cpu_usages, pcie_rx_list = [], []
    running_loss = 0.0
    num_train_samples = len(trainset)

    psutil.cpu_percent(interval=None)
    t_epoch_start = time.perf_counter()
    t_step_end = time.perf_counter()

    for batch_idx, (inputs, labels) in enumerate(trainloader):
        # 1. Lectura de disco y decodificación JPEG en CPU
        t_disk_cpu += time.perf_counter() - t_step_end
        cpu_usages.append(psutil.cpu_percent(interval=None))

        # 2. Transferencia por bus PCIe hacia la GPU
        t0 = time.perf_counter()
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        torch.cuda.synchronize()
        t_pcie += time.perf_counter() - t0

        try:
            pcie_rx_list.append(pynvml.nvmlDeviceGetPcieThroughput(handle, 0))
        except Exception:
            pass

        # 3. Cómputo en GPU (Forward + Backward + Update)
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

        running_loss += loss.item()
        t_step_end = time.perf_counter()

        # Progreso intermedio cada 300 lotes (útil en Food-101 que tiene 1184 lotes)
        if (batch_idx + 1) % 300 == 0:
            print(f"  [Época {epoch}/{EPOCHS} - Lote {batch_idx+1}/{len(trainloader)}] "
                  f"Tiempo transcurrido: {time.perf_counter() - t_epoch_start:.1f}s")

    total_epoch_time = time.perf_counter() - t_epoch_start
    throughput = num_train_samples / total_epoch_time
    avg_loss = running_loss / len(trainloader)

    # 4. Evaluación Top-1 Accuracy en validación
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
    avg_pcie_rx = sum(pcie_rx_list) / len(pcie_rx_list) if pcie_rx_list else 0.0

    # Guardar fila en el CSV
    with open(csv_path, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            DATASET, gpu_name, epoch, f"{total_epoch_time:.4f}", f"{throughput:.2f}",
            f"{t_disk_cpu:.4f}", f"{t_pcie:.4f}", f"{avg_pcie_rx:.1f}", f"{t_gpu:.4f}",
            f"{avg_cpu:.2f}", f"{avg_loss:.4f}", f"{val_acc:.2f}"
        ])

    print(f"Época [{epoch}/{EPOCHS}] | Total: {total_epoch_time:.2f}s ({throughput:.1f} img/s) | "
          f"Disco/CPU: {t_disk_cpu:.2f}s | PCIe: {t_pcie:.2f}s ({avg_pcie_rx:.0f} KB/s) | "
          f"GPU: {t_gpu:.2f}s | CPU: {avg_cpu:.1f}% | Val Top-1: {val_acc:.2f}%")

# Guardar pesos finales del modelo
torch.save(net.state_dict(), weights_path)
print(f"\nEntrenamiento finalizado. CSV guardado en '{csv_path}' y pesos en '{weights_path}'.")