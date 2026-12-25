import os
import re
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# ================== 自适应背景统一为黑底白字 ==================
def to_black_bg(image):
    img = np.array(image.convert('L'))
    h, w = img.shape
    corners = [img[0,0], img[0,-1], img[-1,0], img[-1,-1]]
    bg_mean = np.mean(corners)
    if bg_mean > 127:
        _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return Image.fromarray(binary)

# ================== 模型定义（与训练脚本完全一致） ==================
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

# ================== 预处理 ==================
transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.Lambda(to_black_bg),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# ================== 加载模型 ==================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CNN().to(device)

# 自动查找模型文件
script_dir = os.path.dirname(os.path.abspath(__file__))
possible_names = ['best_model_deeper.pth', 'best_model.pth']
model_path = None
for name in possible_names:
    temp = os.path.join(script_dir, name)
    if os.path.exists(temp):
        model_path = temp
        break
if model_path is None:
    for name in possible_names:
        temp = os.path.join(os.path.dirname(script_dir), name)
        if os.path.exists(temp):
            model_path = temp
            break
if model_path is None:
    raise FileNotFoundError('找不到模型文件')

model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
model.eval()
print(f'已加载模型: {model_path}')

# ================== 预测函数 ==================
def predict(image_path):
    image = Image.open(image_path).convert('RGB')
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_tensor)
        _, pred = torch.max(outputs, 1)
    return pred.item()

# ================== 递归收集图片 ==================
def collect_images(root_dir):
    image_exts = ('.png', '.jpg', '.jpeg', '.bmp')
    samples = []
    for entry in os.listdir(root_dir):
        full_path = os.path.join(root_dir, entry)
        if os.path.isdir(full_path):
            try:
                label = int(entry)
                if not (0 <= label <= 9):
                    label = None
            except:
                label = None
            for f in os.listdir(full_path):
                if f.lower().endswith(image_exts):
                    samples.append((os.path.join(full_path, f), label))
        elif entry.lower().endswith(image_exts):
            match = re.match(r'(\d+)', entry)
            label = int(match.group(1)) if match else None
            samples.append((full_path, label))
    return samples

# ================== 主测试 ==================
if __name__ == '__main__':
    test_dir = os.path.join(script_dir, '..', 'test')
    test_dir = os.path.abspath(test_dir)

    if not os.path.exists(test_dir):
        print(f'测试文件夹不存在: {test_dir}')
        exit()

    samples = collect_images(test_dir)
    if not samples:
        print(f'在 {test_dir} 中未找到任何图片')
        exit()

    print(f'共找到 {len(samples)} 张测试图片\n')
    correct = total = 0

    for img_path, true_label in sorted(samples, key=lambda x: x[0]):
        pred = predict(img_path)
        rel_path = os.path.relpath(img_path, test_dir)
        print(f'{rel_path}  ->  预测: {pred}', end='')

        if true_label is not None:
            total += 1
            if pred == true_label:
                correct += 1
                print('  ✅')
            else:
                print(f'  ❌ (真实: {true_label})')
        else:
            print()

    if total > 0:
        acc = correct / total * 100
        print(f'\n准确率: {acc:.2f}% ({correct}/{total})')
    else:
        print('\n（未提取到真实标签）')
