from pathlib import Path
import cv2
import numpy as np


class DigitEngine:
    def __init__(self):
        self.net = cv2.dnn.readNetFromONNX(np.fromfile(Path(__file__).with_name("digit.onnx"), np.uint8))

    def predict(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        if np.median(np.r_[gray[0], gray[-1], gray[:, 0], gray[:, -1]]) > 127:
            gray = 255 - gray
        if np.ptp(gray) < 25:
            raise ValueError("请先写下一个数字，或换一张对比度更高的图片")
        if gray.shape != (28, 28):
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            x, y, w, h = cv2.boundingRect(mask)
            if min(w, h) == 0:
                raise ValueError("没有检测到笔迹")
            k = 20 / max(w, h)
            a, b = max(1, round(w*k)), max(1, round(h*k))
            crop = cv2.resize(gray[y:y+h, x:x+w], (a, b), interpolation=cv2.INTER_AREA)
            gray = np.zeros((28, 28), np.uint8)
            i, j = (28-b)//2, (28-a)//2
            gray[i:i+b, j:j+a] = crop
        self.net.setInput(((gray.astype(np.float32)/255 - .1307)/.3081)[None, None])
        logits = self.net.forward()[0]
        score = np.exp(logits - logits.max())
        return score / score.sum(), gray
