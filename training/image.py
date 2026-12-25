import os
import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.join(BASE_DIR, 'images')
LABEL_DIR = os.path.join(BASE_DIR, 'labels')
OUTPUT_DIR = os.path.join(BASE_DIR, 'dataset')

# 读取类别
classes_file = os.path.join(LABEL_DIR, 'classes.txt')
if os.path.exists(classes_file):
    with open(classes_file, 'r') as f:
        CLASSES = [line.strip() for line in f.readlines()]
else:
    CLASSES = [str(i) for i in range(10)]
    print('警告：未找到 classes.txt，使用默认 0~9')

# 创建输出文件夹
for cls in CLASSES:
    os.makedirs(os.path.join(OUTPUT_DIR, cls), exist_ok=True)

total_crops = 0

# 遍历 labels 文件夹内所有 .txt 标注文件（跳过 classes.txt）
for label_file in os.listdir(LABEL_DIR):
    if not label_file.endswith('.txt') or label_file == 'classes.txt':
        continue

    base_name = os.path.splitext(label_file)[0]
    # 寻找对应图片
    img_path = None
    for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
        candidate = os.path.join(IMAGE_DIR, base_name + ext)
        if os.path.exists(candidate):
            img_path = candidate
            break
    if img_path is None:
        print(f'[跳过] 未找到图片：{base_name}')
        continue

    image = cv2.imread(img_path)
    if image is None:
        print(f'[跳过] 无法读取图片：{img_path}')
        continue
    h, w = image.shape[:2]

    with open(os.path.join(LABEL_DIR, label_file), 'r') as f:
        lines = f.readlines()

    for i, line in enumerate(lines):
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        try:
            cls_id, xc, yc, bw, bh = map(float, parts)
            cls_id = int(cls_id)
        except:
            continue
        if cls_id < 0 or cls_id >= len(CLASSES):
            continue

        # 反归一化坐标
        xc *= w; yc *= h; bw *= w; bh *= h
        x1 = int(xc - bw/2); y1 = int(yc - bh/2)
        x2 = int(xc + bw/2); y2 = int(yc + bh/2)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        crop = image[y1:y2, x1:x2]
        label_name = CLASSES[cls_id]
        out_name = f'{base_name}_{total_crops}.jpg'
        cv2.imwrite(os.path.join(OUTPUT_DIR, label_name, out_name), crop)
        total_crops += 1

print(f'裁剪完成！总共保存 {total_crops} 张数字图片，输出目录：{OUTPUT_DIR}')
