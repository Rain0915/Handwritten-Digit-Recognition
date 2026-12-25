import os
import random
import numpy as np
from PIL import Image, ImageEnhance, ImageOps

# ================== 配置 ==================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, 'dataset_28x28')   # 统一尺寸后的原始数据
DST_DIR = os.path.join(BASE_DIR, 'dataset_augmented')  # 增强后数据集
TARGET_PER_CLASS = 500      # 每个数字的目标数量
IMG_SIZE = 28

# 增强参数
ROTATION_DEGREE = 15        # 随机旋转角度范围 [-15, +15] 度
BRIGHTNESS_RANGE = (0.8, 1.2)
CONTRAST_RANGE = (0.8, 1.2)
HUE_FACTOR = 0.05           # 色调变化强度（0 表示不变）
# 翻转开关（True/False），不建议启用数字的水平/垂直翻转
ALLOW_HFLIP = False
ALLOW_VFLIP = False

random.seed(42)

def random_augment(image):
    """输入 PIL 灰度图，返回增强后的 PIL 灰度图"""
    # 1. 随机旋转（小幅）
    angle = random.uniform(-ROTATION_DEGREE, ROTATION_DEGREE)
    image = image.rotate(angle, resample=Image.BILINEAR, fillcolor=255)  # 白底填充

    # 2. 亮度调整
    enhancer = ImageEnhance.Brightness(image)
    factor = random.uniform(*BRIGHTNESS_RANGE)
    image = enhancer.enhance(factor)

    # 3. 对比度调整
    enhancer = ImageEnhance.Contrast(image)
    factor = random.uniform(*CONTRAST_RANGE)
    image = enhancer.enhance(factor)

    # 4. 色调调整（需转为 RGB 再操作，然后转回灰度）
    # 灰度图没有色调，这里模拟轻微色偏
    if random.random() < 0.5:   # 50% 概率应用色调变化
        image_rgb = image.convert('RGB')
        # 随机改变某个通道的强度（模拟色调变化）
        r, g, b = image_rgb.split()
        factor = 1.0 + random.uniform(-HUE_FACTOR, HUE_FACTOR)
        # 随机选择一个通道乘以因子
        channel_choice = random.randint(0, 2)
        channels = [r, g, b]
        channels[channel_choice] = channels[channel_choice].point(lambda x: min(255, max(0, int(x * factor))))
        image_rgb = Image.merge('RGB', channels)
        image = image_rgb.convert('L')

    # 5. 水平/垂直翻转（默认关闭）
    if ALLOW_HFLIP and random.random() < 0.3:
        image = ImageOps.mirror(image)
    if ALLOW_VFLIP and random.random() < 0.3:
        image = ImageOps.flip(image)

    return image

# ================== 主程序 ==================
for label in range(10):
    src_label_dir = os.path.join(SRC_DIR, str(label))
    dst_label_dir = os.path.join(DST_DIR, str(label))
    os.makedirs(dst_label_dir, exist_ok=True)

    if not os.path.isdir(src_label_dir):
        print(f'警告：原始文件夹 {src_label_dir} 不存在，跳过')
        continue

    # 获取该类别所有原始图片路径
    original_images = []
    for fname in os.listdir(src_label_dir):
        if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            original_images.append(os.path.join(src_label_dir, fname))

    num_original = len(original_images)
    print(f'类别 {label}: 原始 {num_original} 张 → 目标 {TARGET_PER_CLASS} 张')

    # 如果原始数量已经 ≥ 目标，直接复制（不做增强）
    if num_original >= TARGET_PER_CLASS:
        for i, img_path in enumerate(original_images[:TARGET_PER_CLASS]):
            img = Image.open(img_path).convert('L')
            img.save(os.path.join(dst_label_dir, f'original_{i}.jpg'))
        continue

    # 首先将所有原始图片复制过去（保持原始数据）
    for i, img_path in enumerate(original_images):
        img = Image.open(img_path).convert('L')
        img.save(os.path.join(dst_label_dir, f'original_{i}.jpg'))

    generated = num_original
    attempt = 0
    max_attempt = TARGET_PER_CLASS * 10  # 防止死循环

    # 循环生成增强图片，直到达到目标数量
    while generated < TARGET_PER_CLASS and attempt < max_attempt:
        # 随机选一张原始图片
        src_path = random.choice(original_images)
        img = Image.open(src_path).convert('L')
        aug_img = random_augment(img)
        # 确保尺寸仍为 28x28（旋转后尺寸不变）
        aug_img = aug_img.resize((IMG_SIZE, IMG_SIZE))
        save_name = f'aug_{generated+1:04d}.jpg'
        aug_img.save(os.path.join(dst_label_dir, save_name))
        generated += 1
        attempt += 1

    if generated < TARGET_PER_CLASS:
        print(f'  警告：类别 {label} 最终只生成 {generated} 张，未达到目标')

print('数据增强完成！增强后的数据集保存在：', DST_DIR)
