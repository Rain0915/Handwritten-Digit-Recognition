import os
from PIL import Image, ImageOps

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset_augmented')
DST = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset_inverted')

for label in range(10):
    os.makedirs(os.path.join(DST, str(label)), exist_ok=True)
    src_label = os.path.join(SRC, str(label))
    if not os.path.isdir(src_label): continue
    for f in os.listdir(src_label):
        if f.lower().endswith(('.png','.jpg','.jpeg','.bmp')):
            img = Image.open(os.path.join(src_label, f)).convert('L')
            img = ImageOps.invert(img)  # 白底黑字 → 黑底白字
            img.save(os.path.join(DST, str(label), f))
    print(f'类别 {label} 反转完成')
print('全部完成')
