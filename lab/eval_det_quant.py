"""检测模型量化变体的精度对比：以 FP32（op17）在 640 下的检测结果为基线。"""
import glob
import json
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

ort.set_default_logger_severity(4)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import Detector  # noqa: E402

ROOT = r'D:\dev\models'
VAR = os.path.join(ROOT, 'variants', 'scrfd')
SAMPLES = os.path.join(ROOT, 'samples')
OUT = r'D:\dev\work\out'


def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    w = max(0.0, x2 - x1); h = max(0.0, y2 - y1)
    inter = w * h
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def images():
    out = []
    for n in ('image_T1.jpg', 'image_F1.jpg', 'image_F2.jpg'):
        out.append((n, cv2.imread(os.path.join(SAMPLES, n))))
    for n in ('office1.jpg', 'face0.jpg'):
        out.append((n, cv2.imread(os.path.join(SAMPLES, 'faces', n))))
    return out


def compare(base, cur):
    matched, extra, ious, dsc = 0, 0, [], []
    used = set()
    for d in cur:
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
    return {'gt': len(base), 'det': len(cur), 'matched': matched, 'extra': extra,
            'recall': round(matched / len(base), 3) if base else None,
            'mean_iou': round(float(np.mean(ious)), 3) if ious else None,
            'dscore': round(float(np.mean(dsc)), 3) if dsc else None}


def main():
    imgs = images()
    base_det = Detector(os.path.join(VAR, 'op17.onnx'), size=640)
    base = [(n, base_det.detect(im)) for n, im in imgs]

    rows = []
    for p in sorted(glob.glob(os.path.join(VAR, '*.onnx'))):
        name = os.path.basename(p)
        if name == 'op17.onnx':
            continue
        try:
            d = Detector(p, size=640)
        except Exception as e:
            rows.append({'variant': name, 'error': str(e)[:100]}); continue
        agg = []
        for (n, b), (_, im) in zip(base, imgs):
            try:
                r = compare(b, d.detect(im))
            except Exception as e:
                r = {'error': str(e)[:60]}
            r['image'] = n
            agg.append(r)
        ok = [a for a in agg if 'error' not in a]
        tot_gt = sum(a['gt'] for a in ok); tot_m = sum(a['matched'] for a in ok)
        row = {'variant': name, 'size_kb': round(os.path.getsize(p) / 1024, 1),
               'recall': round(tot_m / tot_gt, 3) if tot_gt else None,
               'extra': sum(a['extra'] for a in ok),
               'mean_iou': round(float(np.mean([a['mean_iou'] for a in ok if a['mean_iou'] is not None])), 3) if ok else None,
               'dscore': round(float(np.mean([a['dscore'] for a in ok if a['dscore'] is not None])), 3) if ok else None,
               'per_image': agg}
        rows.append(row)
        print('%-16s recall=%.3f extra=%d iou=%.3f dscore=%+.3f'
              % (name, row['recall'], row['extra'], row['mean_iou'], row['dscore']), flush=True)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'det_quant.json'), 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print('saved', os.path.join(OUT, 'det_quant.json'))


if __name__ == '__main__':
    main()