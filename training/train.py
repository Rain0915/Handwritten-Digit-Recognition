import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

# ================== 配置 ==================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'dataset_augmented')   # 增强到500张的数据集
BATCH_SIZE = 64
EPOCHS = 50                              # 在线增强需要更长训练时间
LEARNING_RATE = 0.001
VALID_SPLIT = 0.2
RANDOM_SEED = 42
NUM_CLASSES = 10
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MEAN = (0.1307,)
STD = (0.3081,)

# 模型保存路径（根文件夹）
MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'best_model.pth')

print(f'使用设备: {DEVICE}')
print(f'模型将保存到: {MODEL_SAVE_PATH}')

# ================== 数据集定义 ==================
class DigitDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        for label in range(NUM_CLASSES):
            label_dir = os.path.join(root_dir, str(label))
            if not os.path.isdir(label_dir):
                continue
            for fname in os.listdir(label_dir):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    self.samples.append((os.path.join(label_dir, fname), label))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('L')
        if self.transform:
            image = self.transform(image)
        return image, label

# ================== 在线增强预处理流水线 ==================
transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.RandomAffine(
        degrees=15,                # 随机旋转 ±15°
        translate=(0.1, 0.1),      # 随机平移 10%
        scale=(0.9, 1.1),          # 随机缩放 90%~110%
        shear=5                     # 错切
    ),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.5),  # 透视变换
    transforms.ToTensor(),
    transforms.Lambda(lambda x: 1.0 - x),   # 白底黑字 → 黑底白字
    transforms.RandomErasing(p=0.3, scale=(0.02, 0.1)),  # 随机擦除
    transforms.Normalize(MEAN, STD)
])

# ================== 加载数据集 ==================
full_dataset = DigitDataset(DATA_DIR, transform=transform)
val_size = int(len(full_dataset) * VALID_SPLIT)
train_size = len(full_dataset) - val_size
train_dataset, val_dataset = random_split(
    full_dataset, [train_size, val_size],
    generator=torch.Generator().manual_seed(RANDOM_SEED)
)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ================== 模型定义（带 Dropout） ==================
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 5, padding=2)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 5, padding=2)
        self.pool2 = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.3)          # 调整系数，不要太强
        self.fc = nn.Linear(64 * 7 * 7, num_classes)

    def forward(self, x):
        x = self.pool1(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

model = SimpleCNN(num_classes=NUM_CLASSES).to(DEVICE)
print(f'模型参数量: {sum(p.numel() for p in model.parameters()):,}')

# ================== 训练设置 ==================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)  # 加一点权重衰减
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)

def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    return running_loss/total, correct/total

def validate(model, loader, criterion):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return running_loss/total, correct/total

# ================== 训练循环 ==================
train_losses, val_losses = [], []
train_accs, val_accs = [], []
best_val_acc = 0.0

for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
    val_loss, val_acc = validate(model, val_loader, criterion)
    scheduler.step(val_loss)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)

    print(f'Epoch {epoch+1:02d}/{EPOCHS} | '
          f'Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | '
          f'Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}')

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f'  模型已保存到根目录: {MODEL_SAVE_PATH} (最佳验证准确率: {val_acc:.4f})')

print(f'训练完成，最佳验证准确率: {best_val_acc:.4f}')

# ================== 训练曲线 ==================
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(train_losses, label='Train'); plt.plot(val_losses, label='Val')
plt.legend(); plt.title('Loss')
plt.subplot(1,2,2)
plt.plot(train_accs, label='Train'); plt.plot(val_accs, label='Val')
plt.legend(); plt.title('Accuracy')
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, 'training_curve.png'))
plt.show()
