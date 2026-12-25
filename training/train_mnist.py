import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split, ConcatDataset
from torchvision import transforms, datasets
from PIL import Image

# ================== 配置 ==================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'dataset_inverted')   # 反转后的黑底白字数据
BATCH_SIZE = 64
EPOCHS = 20
LR = 0.001
DEVICE = torch.device('cpu')
MEAN, STD = (0.1307,), (0.3081,)

# ================== 你的数据集类（已修正） ==================
class YourDigitDataset(Dataset):
    def __init__(self, root, transform=None):
        self.transform = transform          # 必须保存
        self.samples = []
        for lbl in range(10):
            d = os.path.join(root, str(lbl))
            if not os.path.isdir(d):
                continue
            for f in os.listdir(d):
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    self.samples.append((os.path.join(d, f), lbl))
        print(f'你的数据: {len(self.samples)} 张')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('L')
        if self.transform:
            img = self.transform(img)
        return img, label

# ================== 预处理 ==================
transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

# ================== 加载数据 ==================
your_ds = YourDigitDataset(DATA_DIR, transform)
mnist = datasets.MNIST('./data', train=True, download=True, transform=transform)
full = ConcatDataset([your_ds, mnist])
print(f'合并后总数据: {len(full)} 张')

train_size = int(len(full) * 0.8)
val_size = len(full) - train_size
train_ds, val_ds = random_split(full, [train_size, val_size])
train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, BATCH_SIZE)

# ================== 模型 ==================
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.net(x)

model = CNN().to(DEVICE)
print(f'模型参数量: {sum(p.numel() for p in model.parameters()):,}')

# ================== 训练 ==================
opt = optim.Adam(model.parameters(), lr=LR)
crit = nn.CrossEntropyLoss()

for epoch in range(EPOCHS):
    model.train()
    for im, lb in train_loader:
        im, lb = im.to(DEVICE), lb.to(DEVICE)
        opt.zero_grad()
        loss = crit(model(im), lb)
        loss.backward()
        opt.step()

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for im, lb in val_loader:
            im, lb = im.to(DEVICE), lb.to(DEVICE)
            pred = model(im).argmax(1)
            correct += (pred == lb).sum().item()
            total += lb.size(0)
    acc = correct / total
    print(f'Epoch {epoch+1:02d}/{EPOCHS} | Val Acc: {acc:.4f}')

torch.save(model.state_dict(), os.path.join(BASE_DIR, 'best_model_deeper.pth'))
print('训练完成，模型已保存为 best_model_deeper.pth')
