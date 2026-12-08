"""INT8 静态量化 + FP32/INT8 精度与延迟对比（桌面端）。"""
import glob
import os
import statistics
import time

import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

import pipeline as P

MODELS = P.MODELS
OUT = os.path.join(MODELS, 'onnx_int8')
os.makedirs(OUT, exist_ok=True)
SAMPLES = os.path.join(MODELS, 'samples')


# ---------------------------------------------------------------- 校准数据
def collect_calib():
    det = P.Detector()
    images = [cv2.imread(p) for p in glob.glob(os.path.join(SAMPLES, '*.jpg'))]
    images += [cv2.imread(p) for p in glob.glob(os.path.join(SAMPLES, 'faces', '*.jpg'))]
    images = [im for im in images if im is not None]

    det_inputs, rec_inputs, liv_inputs = [], [], []
    for img in images:
        h0, w0 = img.shape[:2]
        im = np.zeros((640, 640, 3), np.uint8)
        scale = min(640 / h0, 640 / w0)
        im[:int(h0 * scale), :int(w0 * scale)] = cv2.resize(img, (int(w0 * scale), int(h0 * scale)))
        blob = cv2.dnn.blobFromImage(im, 1.0 / 128, (640, 640), (127.5, 127.5, 127.5), swapRB=True)
        det_inputs.append(blob)

        for f in det.detect(img):
            aligned = P.align(img, f['kps'])
            rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
            rec_inputs.append(np.transpose((rgb - 127.5) / 127.5, (2, 0, 1))[None])

            x1, y1, x2, y2 = f['bbox']
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            w, h = (x2 - x1) * 2.7, (y2 - y1) * 2.7
            nx1, ny1 = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
            nx2, ny2 = int(min(img.shape[1], cx + w / 2)), int(min(img.shape[0], cy + h / 2))
            patch = cv2.resize(img[ny1:ny2, nx1:nx2], (80, 80)).astype(np.float32)
            liv_inputs.append(np.transpose(patch, (2, 0, 1))[None])
    print('calib: det=%d rec=%d liv=%d' % (len(det_inputs), len(rec_inputs), len(liv_inputs)), flush=True)
    return det_inputs, rec_inputs, liv_inputs


class Reader(CalibrationDataReader):
    def __init__(self, feeds):
        self.feeds = feeds
        self.i = 0

    def get_next(self):
        if self.i >= len(self.feeds):
            return None
        v = self.feeds[self.i]
        self.i += 1
        return v

    def rewind(self):
        self.i = 0


def quantize(src, dst, feeds, input_name):
    reader = Reader([{input_name: f} for f in feeds])
    for per_channel in (True, False):
        quantize_static(src, dst, reader, quant_format=QuantFormat.QDQ,
                        per_channel=per_channel, weight_type=QuantType.QInt8,
                        activation_type=QuantType.QUInt8)
        try:
            sess_of(dst)
            print('  %-22s %7.1f KB -> %6.1f KB (per_channel=%s)' % (
                os.path.basename(dst), os.path.getsize(src) / 1024, os.path.getsize(dst) / 1024, per_channel), flush=True)
            return
        except Exception as e:
            print('  per_channel=%s 不可加载: %s' % (per_channel, str(e)[-60:]), flush=True)
            reader.rewind()


def to_opset13plus(path):
    """opset<13 的模型不支持 per-channel DequantizeLinear，先升到 17。"""
    import onnx
    from onnx import version_converter
    m = onnx.load(path)
    cur = m.opset_import[0].version
    if cur >= 13:
        return path
    out = path.replace('.onnx', '_op17.onnx')
    if os.path.exists(out):
        return out
    try:
        converted = version_converter.convert_version(m, 17)
        onnx.save(converted, out)
        sess_of(out)  # 确认能加载
        return out
    except Exception as e:
        print('  opset 升级失败（%s），退回原模型' % str(e)[:60], flush=True)
        return path


# ---------------------------------------------------------------- 评测
def bench(sess, name, feed, n=60):
    for _ in range(5):
        sess.run(None, {name: feed})
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        sess.run(None, {name: feed})
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    return {'p50': ts[len(ts) // 2], 'p95': ts[int(len(ts) * 0.95)], 'mean': statistics.mean(ts)}


def sess_of(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    return ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])


def l2(v):
    return v / np.linalg.norm(v)


if __name__ == '__main__':
    det_i, rec_i, liv_i = collect_calib()
    print('quantizing:', flush=True)
    pairs = [
        (os.path.join(MODELS, 'insightface', 'scrfd_500m_kps.onnx'), 'scrfd_500m_kps_int8.onnx', det_i),
        (os.path.join(MODELS, 'onnx', 'edgeface_xxs.onnx'), 'edgeface_xxs_int8.onnx', rec_i),
        (os.path.join(MODELS, 'onnx', 'minifasnetv2.onnx'), 'minifasnetv2_int8.onnx', liv_i),
    ]
    for src, dst_name, feeds in pairs:
        dst = os.path.join(OUT, dst_name)
        src = to_opset13plus(src)
        s = sess_of(src)
        quantize(src, dst, feeds, s.get_inputs()[0].name)

    print('\n-- 精度对比 --', flush=True)
    # EdgeFace: 余弦相似度（FP32 vs INT8）
    s32, s8 = sess_of(to_opset13plus(os.path.join(MODELS, 'onnx', 'edgeface_xxs.onnx'))), sess_of(os.path.join(OUT, 'edgeface_xxs_int8.onnx'))
    name = s32.get_inputs()[0].name
    sims = []
    for f in rec_i[:40]:
        a = l2(s32.run(None, {name: f})[0][0])
        b = l2(s8.run(None, {name: f})[0][0])
        sims.append(float(a @ b))
    print('EdgeFace   FP32/INT8 余弦相似度: min=%.4f mean=%.4f' % (min(sims), statistics.mean(sims)))

    # MiniFASNet: real_score 偏差
    s32, s8 = sess_of(to_opset13plus(os.path.join(MODELS, 'onnx', 'minifasnetv2.onnx'))), sess_of(os.path.join(OUT, 'minifasnetv2_int8.onnx'))
    name = s32.get_inputs()[0].name
    d = []
    for f in liv_i[:40]:
        a = s32.run(None, {name: f})[0][0]
        b = s8.run(None, {name: f})[0][0]
        pa = np.exp(a - a.max()) / np.exp(a - a.max()).sum()
        pb = np.exp(b - b.max()) / np.exp(b - b.max()).sum()
        d.append(abs(float(pa[1]) - float(pb[1])))
    print('MiniFASNet real_score 绝对偏差: max=%.4f mean=%.4f' % (max(d), statistics.mean(d)))

    # 检测：FP32 vs INT8 检出数量
    s32, s8 = sess_of(to_opset13plus(os.path.join(MODELS, 'insightface', 'scrfd_500m_kps.onnx'))), sess_of(os.path.join(OUT, 'scrfd_500m_kps_int8.onnx'))
    name = s32.get_inputs()[0].name
    for i, f in enumerate(det_i):
        a, b = s32.run(None, {name: f}), s8.run(None, {name: f})
        ca = int((a[0].reshape(-1) > 0.5).sum())
        cb = int((b[0].reshape(-1) > 0.5).sum())
        print('  det image%-2d 候选数 FP32=%d INT8=%d' % (i, ca, cb))

    print('\n-- 延迟对比（CPU 4 线程, 60 次） --', flush=True)
    for label, path, feeds in [
        ('SCRFD-500M  ', to_opset13plus(os.path.join(MODELS, 'insightface', 'scrfd_500m_kps.onnx')), det_i[0]),
        ('SCRFD-500M i8', os.path.join(OUT, 'scrfd_500m_kps_int8.onnx'), det_i[0]),
        ('EdgeFace    ', to_opset13plus(os.path.join(MODELS, 'onnx', 'edgeface_xxs.onnx')), rec_i[0]),
        ('EdgeFace i8 ', os.path.join(OUT, 'edgeface_xxs_int8.onnx'), rec_i[0]),
        ('MiniFASNet  ', to_opset13plus(os.path.join(MODELS, 'onnx', 'minifasnetv2.onnx')), liv_i[0]),
        ('MiniFASNet i8', os.path.join(OUT, 'minifasnetv2_int8.onnx'), liv_i[0]),
    ]:
        s = sess_of(path)
        r = bench(s, s.get_inputs()[0].name, feeds)
        print('  %-14s P50=%6.2fms  P95=%6.2fms  mean=%6.2fms' % (label, r['p50'], r['p95'], r['mean']))
    print('DONE')