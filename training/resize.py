# resize_to_28.py
import os
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, 'dataset')          # 原始裁剪图
DST_DIR = os.path.join(BASE_DIR, 'dataset_28x28')    # 输出统一尺寸图片
TARGET_SIZE = (28, 28)

for label in range(10):
    src_label_dir = os.path.join(SRC_DIR, str(label))
    dst_label_dir = os.path.join(DST_DIR, str(label))
    os.makedirs(dst_label_dir, exist_ok=True)

    if not os.path.isdir(src_label_dir):
        print(f'警告：{src_label_dir} 不存在，跳过')
        continue

    for fname in os.listdir(src_label_dir):
        if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            img_path = os.path.join(src_label_dir, fname)
            img = Image.open(img_path).convert('L')         # 灰度
            img = img.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
            save_path = os.path.join(dst_label_dir, fname)
            img.save(save_path)
            print(f'已保存：{save_path}')

print('完成！所有图片已调整为 28x28，保存在 dataset_28x28 文件夹。')
