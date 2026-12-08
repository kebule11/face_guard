"""EdgeFace INT8 量化方案对比：找出既能瘦身又不毁特征的配置。"""
import os

import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

import pipeline as P

IMG = ['G:/dev/models/samples/image_T1.jpg', 'G:/dev/models/samples/image_F1.jpg',
       'G:/dev/models/samples/faces/office1.jpg']
SRC = 'G:/dev/models/onnx/edgeface_xxs_op17.onnx'
OUT = 'G:/dev/models/onnx_int8'


def sess(p):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    return ort.InferenceSession(p, so, providers=['CPUExecutionProvider'])


def l2(v):
    return v / np.linalg.norm(v)


class R(CalibrationDataReader):
    def __init__(self, feeds):
        self.feeds = feeds
        self.i = 0

    def get_next(self):
        if self.i >= len(self.feeds):
            return None
        self.i += 1
        return {'input': self.feeds[self.i - 1]}


def collect():
    det = P.Detector()
    feeds = []
    for path in IMG:
        img = cv2.imread(path)
        for f in det.detect(img)[:8]:
            al = P.align(img, f['kps'])
            rgb = cv2.cvtColor(al, cv2.COLOR_BGR2RGB).astype(np.float32)
            feeds.append(np.transpose((rgb - 127.5) / 127.5, (2, 0, 1))[None])
    return feeds


def cos_stats(fp, path, feeds):
    q = sess(path)
    cs = []
    for f in feeds[:10]:
        a = l2(fp.run(None, {'input': f})[0][0])
        b = l2(q.run(None, {'input': f})[0][0])
        cs.append(float(a @ b))
    return min(cs), float(np.mean(cs))


def main():
    feeds = collect()
    print('calib faces', len(feeds), flush=True)
    fp = sess(SRC)
    tests = {
        'conv_matmul_gemm': dict(op_types_to_quantize=['Conv', 'MatMul', 'Gemm']),
        'excl_head': dict(op_types_to_quantize=['Conv', 'MatMul', 'Gemm'], nodes_to_exclude=['model.head.fc']),
        'int8_act': dict(op_types_to_quantize=['Conv', 'MatMul', 'Gemm'], activation_type=QuantType.QInt8),
        'excl_head_i8': dict(op_types_to_quantize=['Conv', 'MatMul', 'Gemm'],
                             nodes_to_exclude=['model.head.fc'], activation_type=QuantType.QInt8),
    }
    for name, kw in tests.items():
        kw = dict(kw)
        act = kw.pop('activation_type', QuantType.QUInt8)
        out = os.path.join(OUT, 'ef_%s.onnx' % name)
        quantize_static(SRC, out, R(feeds), quant_format=QuantFormat.QDQ, per_channel=True,
                        weight_type=QuantType.QInt8, activation_type=act, **kw)
        mn, mean = cos_stats(fp, out, feeds)
        print('%-16s min=%.4f mean=%.4f  %.1fKB' % (name, mn, mean, os.path.getsize(out) / 1024), flush=True)


if __name__ == '__main__':
    main()