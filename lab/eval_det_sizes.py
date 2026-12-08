"""检测输入尺寸扫描：640 / 480 / 320 的精度与延迟对比。

做法：同一批样图，用 640 的结果作为基线；其余尺寸先按面积比缩放回原图坐标，
再用 IoU >= 0.5 与基线框配对，统计召回 / 多余框 / 平均分数差 / 平均 IoU。
"""
import json
import os
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

ort.set_default_logger_severity(3)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import Detector  # noqa: E402

ROOT = r'D:\dev\models'
SAMPLES = os.path.join(ROOT, 'samples')


def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    w = max(0.0, x2 - x1); h = max(0.0, y2 - y1)
    inter = w * h
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def run_size(model, size, img, reps=20):
    det = Detector(model, size=size)
    det.detect(img)  # warm
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        det.detect(img)
        ts.append((time.perf_counter() - t) * 1000)
    ts = np.array(ts)
    return det.detect(img), {'p50': round(float(np.percentile(ts, 50)), 2),
                             'p95': round(float(np.percentile(ts, 95)), 2)}


def main():
    model = os.path.join(ROOT, 'insightface', 'scrfd_500m_kps.onnx')
    images = []
    for name in ('image_T1.jpg', 'image_F1.jpg', 'image_F2.jpg'):
        p = os.path.join(SAMPLES, name)
        if os.path.exists(p):
            images.append((name, cv2.imread(p)))
    for name in ('office1.jpg', 'face0.jpg'):
        p = os.path.join(SAMPLES, 'faces', name)
        if os.path.exists(p):
            images.append((name, cv2.imread(p)))

    rows = []
    for name, img in images:
        base, base_t = run_size(model, 640, img)
        for size in (480, 320):
            dets, t = run_size(model, size, img)
            matched, extra, ious, dsc = 0, 0, [], []
            used = set()
            for d in dets:
                best_i, best_iou = -1, 0.0
                for j, b in enumerate(base):
                    if j in used:
                        continue
                    v = iou(d['bbox'], b['bbox'])
                    if v > best_iou:
                        best_i, best_iou = j, v
                if best_i >= 0 and best_iou >= 0.5:
                    matched += 1; used.add(best_i); ious.append(best_iou)
                    dsc.append(d['score'] - base[best_i]['score'])
                else:
                    extra += 1
            rows.append({'image': name, 'size': size, 'gt': len(base), 'det': len(dets),
                         'matched': matched, 'extra': extra,
                         'recall': round(matched / len(base), 3) if base else None,
                         'mean_iou': round(float(np.mean(ious)), 3) if ious else None,
                         'dscore': round(float(np.mean(dsc)), 3) if dsc else None,
                         **t})
            print('%-14s size=%3d gt=%2d det=%2d match=%2d extra=%d recall=%.2f iou=%.3f dscore=%+.3f p50=%6.2fms'
                  % (name, size, len(base), len(dets), matched, extra,
                     rows[-1]['recall'] or 0, rows[-1]['mean_iou'] or 0,
                     rows[-1]['dscore'] or 0, t['p50']), flush=True)

    out = os.path.join(r'D:\dev\work\out', 'det_sizes.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print('saved', out)


if __name__ == '__main__':
    main()