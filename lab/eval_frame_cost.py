"""端到端单帧成本：检测 + 对齐 + 识别 + 活体，比较 FP32 / INT8 / 输入尺寸的组合。"""
import json
import os
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

ort.set_default_logger_severity(4)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import Detector, Liveness, Recognizer, align  # noqa: E402

ROOT = r'D:\dev\models'
VAR = os.path.join(ROOT, 'variants')
SAMPLES = os.path.join(ROOT, 'samples')
OUT = r'D:\dev\work\out'


def build(det_path, rec_path, live_path, size):
    return Detector(det_path, size=size), Recognizer(rec_path), Liveness(live_path)


def frame_cost(det, rec, live, img, reps=15):
    # warm
    d = det.detect(img)
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        dets = det.detect(img)
        for d in dets[:5]:
            a = align(img, d['kps'])
            rec.embed(a)
            live.predict(img, d['bbox'])
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.percentile(ts, 50)), len(dets)


def main():
    img = cv2.imread(os.path.join(SAMPLES, 'faces', 'office1.jpg'))
    configs = [
        ('fp32_640', os.path.join(ROOT, 'insightface', 'scrfd_500m_kps.onnx'),
         os.path.join(ROOT, 'onnx', 'edgeface_xxs.onnx'), os.path.join(ROOT, 'onnx', 'minifasnetv2.onnx'), 640),
        ('int8_640', os.path.join(VAR, 'scrfd', 'pc_ops.onnx'),
         os.path.join(VAR, 'edgeface', 'pc_ops.onnx'), os.path.join(VAR, 'minifas', 'pc_ops.onnx'), 640),
        ('fp32_480', os.path.join(ROOT, 'insightface', 'scrfd_500m_kps.onnx'),
         os.path.join(ROOT, 'onnx', 'edgeface_xxs.onnx'), os.path.join(ROOT, 'onnx', 'minifasnetv2.onnx'), 480),
        ('int8_480', os.path.join(VAR, 'scrfd', 'pc_ops.onnx'),
         os.path.join(VAR, 'edgeface', 'pc_ops.onnx'), os.path.join(VAR, 'minifas', 'pc_ops.onnx'), 480),
        ('fp32_320', os.path.join(ROOT, 'insightface', 'scrfd_500m_kps.onnx'),
         os.path.join(ROOT, 'onnx', 'edgeface_xxs.onnx'), os.path.join(ROOT, 'onnx', 'minifasnetv2.onnx'), 320),
        ('int8_320', os.path.join(VAR, 'scrfd', 'pc_ops.onnx'),
         os.path.join(VAR, 'edgeface', 'pc_ops.onnx'), os.path.join(VAR, 'minifas', 'pc_ops.onnx'), 320),
    ]
    rows = []
    for name, d, r, l, size in configs:
        try:
            det, rec, live = build(d, r, l, size)
            ms, nf = frame_cost(det, rec, live, img)
            rows.append({'config': name, 'size': size, 'faces': nf, 'frame_p50_ms': round(ms, 2)})
            print('%-10s size=%3d faces=%2d  frame %.1f ms' % (name, size, nf, ms), flush=True)
        except Exception as e:
            rows.append({'config': name, 'error': str(e)[:90]})
            print(name, 'FAIL', str(e)[:90], flush=True)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'frame_cost.json'), 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print('saved', os.path.join(OUT, 'frame_cost.json'))


if __name__ == '__main__':
    main()