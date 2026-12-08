"""把 EdgeFace-XXS 与 MiniFASNetV2 的 PyTorch 权重导出为 ONNX，并做数值一致性校验。"""
import os
import sys
import time

import numpy as np
import torch

ROOT = r'D:\dev\models'
OUT = os.path.join(ROOT, 'onnx')
os.makedirs(OUT, exist_ok=True)


def export(model, dummy, path, in_name, out_name):
    model.eval()
    t = time.time()
    try:
        torch.onnx.export(model, dummy, path, input_names=[in_name], output_names=[out_name],
                          opset_version=12, do_constant_folding=True, dynamo=False)
    except TypeError:
        torch.onnx.export(model, dummy, path, input_names=[in_name], output_names=[out_name],
                          opset_version=12, do_constant_folding=True)
    print('  exported %s  %.1f KB  %.1fs' % (path, os.path.getsize(path) / 1024, time.time() - t), flush=True)


def verify(model, dummy, path, in_name):
    import onnxruntime as ort
    with torch.no_grad():
        ref = model(dummy).numpy()
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    got = sess.run(None, {in_name: dummy.numpy()})[0]
    diff = float(np.max(np.abs(ref - got)))
    print('  onnxruntime vs torch: max|diff| = %.3e  out_shape=%s' % (diff, got.shape), flush=True)
    return diff


def do_minifasnet():
    print('[MiniFASNetV2]', flush=True)
    sys.path.insert(0, os.path.join(ROOT, 'repos', 'silentface'))
    from src.model_lib.MiniFASNet import MiniFASNetV2
    from src.utility import get_kernel
    kernel = get_kernel(80, 80)
    print('  conv6_kernel =', kernel, flush=True)
    model = MiniFASNetV2(conv6_kernel=kernel)
    sd = torch.load(os.path.join(ROOT, 'repos', 'silentface', 'resources', 'anti_spoof_models',
                                 '2.7_80x80_MiniFASNetV2.pth'), map_location='cpu')
    if next(iter(sd)).startswith('module.'):
        sd = {k[7:]: v for k, v in sd.items()}
    model.load_state_dict(sd)
    n = sum(p.numel() for p in model.parameters())
    print('  params = %.2f M' % (n / 1e6), flush=True)
    dummy = torch.randn(1, 3, 80, 80)
    path = os.path.join(OUT, 'minifasnetv2.onnx')
    export(model, dummy, path, 'input', 'logits')
    verify(model, dummy, path, 'input')


def do_edgeface():
    print('[EdgeFace-XXS]', flush=True)
    sys.path.insert(0, os.path.join(ROOT, 'repos', 'edgeface'))
    from backbones import get_model
    model = get_model('edgeface_xxs')
    sd = torch.load(os.path.join(ROOT, 'repos', 'edgeface', 'checkpoints', 'edgeface_xxs.pt'), map_location='cpu')
    model.load_state_dict(sd)
    n = sum(p.numel() for p in model.parameters())
    print('  params = %.2f M' % (n / 1e6), flush=True)
    dummy = torch.randn(1, 3, 112, 112)
    path = os.path.join(OUT, 'edgeface_xxs.onnx')
    export(model, dummy, path, 'input', 'embedding')
    verify(model, dummy, path, 'input')


if __name__ == '__main__':
    print('torch', torch.__version__, flush=True)
    do_minifasnet()
    do_edgeface()
    print('DONE', flush=True)