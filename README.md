# DigitInk · 手写数字识别

[**下载 Windows x64 版 · v1.0.0**](https://github.com/Rain0915/Handwritten-Digit-Recognition/releases/download/v1.0.0/DigitInk-v1.0.0-Windows-x64.zip) · [发布说明](https://github.com/Rain0915/Handwritten-Digit-Recognition/releases/tag/v1.0.0)

离线识别单个 0–9 数字。原项目的五层卷积网络以 ONNX 形式随程序提供，使用 OpenCV DNN 在 CPU 上推理。无需联网或另外安装显卡驱动。

![手写工作台](preview.png)

## 使用

- 在黑色画板上用鼠标写一个数字，停笔约半秒即可识别。多笔画数字可以先关闭自动识别，写完后点击「识别数字」。Ctrl+Z 撤销，支持调笔宽和保存 PNG。
- 「打开图片」或拖入图片。建议用纯色背景、清晰单字，导入多位数或复杂照片可能误判。右侧显示 28 × 28 模型输入、预测和十类概率。概率不等于准确率。
- 「批量识别」递归读取子目录。直接父目录名为 0–9 时作为真值标签，其他图片也会识别，但不计入标签匹配率。在历史记录中导出 CSV。

## 验证和训练

原项目 test 下 5,000 张图片中有 4,811 张与目录标签匹配（96.22%）。数据集可能包含训练样本的派生图片，此数值不能代表独立测试集泛化能力。

training/ 保留数据处理和训练脚本，单独安装该目录的 requirements.txt。自建数据可放到 training/dataset_inverted/0 至 9 各目录，再运行 train_mnist.py 与 MNIST 混合训练。train.py 为较浅的基线，桌面程序使用深层模型。export.py 从 best_model_deeper.pth 生成 digit.onnx。重新训练或导出会更新同名文件，建议先备份权重。原始标注对应的整页图片不齐全，建议直接使用已有裁剪集。源代码包不含原图、测试数据与 PyTorch 权重。

## Windows 运行

本机完整版双击 dist/DigitInk/DigitInk.exe。请保留旁边的 _internal 目录，移动软件时复制整个 DigitInk 文件夹。历史保存在 %LOCALAPPDATA%/RainApps/DigitInk/history.db，可能含图片路径，可在「历史记录」中清空。

源代码版在 Windows 64 位 Python 3.11 虚拟环境内运行。源代码 ZIP 不含 EXE。

```
python -m pip install -r requirements.txt
python main.py
```

安装 pyinstaller==6.22.3 后运行 build.cmd 生成桌面程序。运行 python main.py --check 可自动进行界面自检并在当前目录产生测试输出。请在空白测试目录运行自检，避免覆盖之前的测试文件。
