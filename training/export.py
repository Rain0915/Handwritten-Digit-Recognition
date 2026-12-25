from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh


def convert(params, target):
    nodes, weights = [], []
    prev = "input"
    for i in range(23):
        if i == 21:
            continue
        args, opts = [prev], {}
        if i in (0, 3, 7, 10, 14):
            op, opts = "Conv", dict(kernel_shape=[3, 3], pads=[1]*4)
        elif i in (1, 4, 8, 11, 15):
            op = "BatchNormalization"
        elif i in (6, 13, 17):
            op, opts = "MaxPool", dict(kernel_shape=[2, 2], strides=[2, 2])
        elif i == 18:
            op = "Flatten"
        elif i in (19, 22):
            op, opts = "Gemm", dict(transB=1)
        else:
            op = "Relu"
        if op in ("Conv", "BatchNormalization", "Gemm"):
            keys = ["weight", "bias"]
            if op == "BatchNormalization":
                keys.extend(["running_mean", "running_var"])
            for k in keys:
                name = f"net.{i}.{k}"
                weights.append(nh.from_array(params[name], name))
                args.append(name)
        prev = f"layer{i}"
        nodes.append(h.make_node(op, args, [prev], **opts))
    graph = h.make_graph(nodes, "DigitCNN", [h.make_tensor_value_info("input", 1, ["N", 1, 28, 28])],
                         [h.make_tensor_value_info(prev, 1, ["N", 10])], weights)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    onnx.save(model, target)


if __name__ == "__main__":
    import torch
    folder = Path(__file__).resolve().parent
    state = torch.load(folder / "best_model_deeper.pth", weights_only=True, map_location="cpu")
    convert({k: v.numpy() for k, v in state.items()}, folder.parent / "digit.onnx")
