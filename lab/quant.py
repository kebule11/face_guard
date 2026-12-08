"""生成量化变体：FP32 / 静态 per-channel / 静态 per-tensor / 静态仅 Conv / 动态 / 仅 Conv 动态。

产物统一放 D:\dev\models\variants\<model>\<variant>.onnx，并写 manifest.json 记录每个文件的
ops 集合、per_channel、激活类型、大小。
"""
import json
import os

import numpy as np
import onnx
from onnx import version_converter
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_dynamic,
                                      quantize_static)

ROOT = r'D:\dev\models'
OUT = os.path.join(ROOT, 'variants')
SAMPLES = os.path.join(ROOT, 'samples')


# ---------- 校准数据 ----------
class ListReader(CalibrationDataReader):
    def __init__(self, name, blobs):
        self.name = name
        self.it = iter(blobs)

    def get_next(self):
        b = next(self.it, None)
        if b is None:
            return None
        return {self.name: b}


def det_blobs(size=640, limit=8):
    import cv2
    blobs = []
    paths = [os.path.join(SAMPLES, n) for n in ('image_T1.jpg', 'image_F1.jpg', 'image_F2.jpg')]
    paths.append(os.path.join(SAMPLES, 'faces', 'office1.jpg'))
    for p in paths:
        if not os.path.exists(p):
            continue
        img = cv2.imread(p)
        h0, w0 = img.shape[:2]
        im = np.zeros((size, size, 3), dtype=np.uint8)
        s = min(size / h0, size / w0)
        im[:int(h0 * s), :int(w0 * s)] = cv2.resize(img, (int(w0 * s), int(h0 * s)))
        blobs.append(cv2.dnn.blobFromImage(im, 1 / 128, (size, size), (127.5, 127.5, 127.5), swapRB=True))
        if len(blobs) >= limit:
            break
    return blobs


def face_blobs():
    """对齐后的 112x112 人脸（RGB, (x-127.5)/127.5），用检测器取 office1 里的人脸。"""
    import cv2
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from pipeline import Detector, align

    det = Detector()
    blobs = []
    for p in (os.path.join(SAMPLES, 'faces', 'office1.jpg'),
              os.path.join(SAMPLES, 'image_T1.jpg'),
              os.path.join(SAMPLES, 'image_F1.jpg')):
        if not os.path.exists(p):
            continue
        img = cv2.imread(p)
        for d in det.detect(img)[:8]:
            a = align(img, d['kps'])
            rgb = cv2.cvtColor(a, cv2.COLOR_BGR2RGB).astype(np.float32)
            blobs.append(((rgb - 127.5) / 127.5).transpose(2, 0, 1)[None])
    return blobs


def live_blobs():
    """80x80 活体块（BGR 0..255，不归一化）。"""
    import cv2
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from pipeline import Detector

    det = Detector()
    blobs = []
    for name in ('image_T1.jpg', 'image_F1.jpg', 'image_F2.jpg'):
        p = os.path.join(SAMPLES, name)
        if not os.path.exists(p):
            continue
        img = cv2.imread(p)
        for d in det.detect(img)[:3]:
            x1, y1, x2, y2 = d['bbox']
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            w, h = (x2 - x1) * 2.7, (y2 - y1) * 2.7
            nx1, ny1 = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
            nx2, ny2 = int(min(img.shape[1], cx + w / 2)), int(min(img.shape[0], cy + h / 2))
            patch = cv2.resize(img[ny1:ny2, nx1:nx2], (80, 80)).astype(np.float32)
            blobs.append(np.transpose(patch, (2, 0, 1))[None])
    return blobs


# ---------- 量化 ----------
def upgrade(model_path, out_path, opset=17):
    m = onnx.load(model_path)
    cur = max(i.version for i in m.opset_import)
    if cur < opset:
        m = version_converter.convert_version(m, opset)
    onnx.save(m, out_path)
    return out_path


def build(src, dst, reader, per_channel=True, ops=None, weight=QuantType.QInt8,
          act=QuantType.QUInt8, method=CalibrationMethod.MinMax):
    quantize_static(src, dst, reader,
                    quant_format=QuantFormat.QDQ,
                    per_channel=per_channel,
                    weight_type=weight,
                    activation_type=act,
                    calibrate_method=method,
                    op_types_to_quantize=ops,
                    extra_options={'ActivationSymmetric': False, 'WeightSymmetric': True})
    return dst


def main():
    os.makedirs(OUT, exist_ok=True)
    manifest = []

    jobs = [
        ('scrfd', os.path.join(ROOT, 'insightface', 'scrfd_500m_kps.onnx'), det_blobs(640), ['Conv', 'MatMul', 'Gemm']),
        ('edgeface', os.path.join(ROOT, 'onnx', 'edgeface_xxs.onnx'), face_blobs(), ['Conv', 'MatMul', 'Gemm']),
        ('minifas', os.path.join(ROOT, 'onnx', 'minifasnetv2.onnx'), live_blobs(), ['Conv', 'MatMul', 'Gemm']),
    ]

    for tag, src, blobs, ops in jobs:
        if not os.path.exists(src):
            print('skip (missing)', src)
            continue
        d = os.path.join(OUT, tag)
        os.makedirs(d, exist_ok=True)
        sess_name = None

        import onnxruntime as ort
        s = ort.InferenceSession(src, providers=['CPUExecutionProvider'])
        sess_name = s.get_inputs()[0].name

        up = os.path.join(d, 'op17.onnx')
        upgrade(src, up)

        variants = [
            ('pc_ops', dict(per_channel=True, ops=ops, method=CalibrationMethod.MinMax)),
            ('pc_all', dict(per_channel=True, ops=None, method=CalibrationMethod.MinMax)),
            ('pt_ops', dict(per_channel=False, ops=ops, method=CalibrationMethod.MinMax)),
            ('pc_conv', dict(per_channel=True, ops=['Conv'], method=CalibrationMethod.MinMax)),
            ('pc_ops_pct', dict(per_channel=True, ops=ops, method=CalibrationMethod.Percentile)),
        ]
        for name, kw in variants:
            dst = os.path.join(d, name + '.onnx')
            try:
                build(up, dst, ListReader(sess_name, blobs), **kw)
                manifest.append(dict(model=tag, variant=name, size=os.path.getsize(dst),
                                     per_channel=kw['per_channel'], ops=kw['ops'] or 'all',
                                     method=str(kw['method']).split('.')[-1]))
                print('%-10s %-12s %8.1f KB' % (tag, name, os.path.getsize(dst) / 1024), flush=True)
            except Exception as e:
                print('%-10s %-12s FAILED %s' % (tag, name, str(e)[:80]), flush=True)

        # 动态量化（权重 QInt8，激活运行时量化）
        try:
            dst = os.path.join(d, 'dyn_int8.onnx')
            quantize_dynamic(up, dst, weight_type=QuantType.QInt8, per_channel=True)
            manifest.append(dict(model=tag, variant='dyn_int8', size=os.path.getsize(dst),
                                 per_channel=True, ops='dynamic', method='dynamic'))
            print('%-10s %-12s %8.1f KB' % (tag, 'dyn_int8', os.path.getsize(dst) / 1024), flush=True)
        except Exception as e:
            print('%-10s dyn_int8 FAILED %s' % (tag, str(e)[:80]), flush=True)

    with open(os.path.join(OUT, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print('saved manifest:', os.path.join(OUT, 'manifest.json'))


if __name__ == '__main__':
    main()