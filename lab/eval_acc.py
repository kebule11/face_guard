"""量化变体的精度评估：识别余弦、活体偏差与判定一致性、检测召回。

对比基准一律是同源的 FP32 模型（转换脚本导出的 op17 版本），确保差异只来自量化。
"""
import json
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import Detector, align  # noqa: E402

ROOT = r'D:\dev\models'
VAR = os.path.join(ROOT, 'variants')
SAMPLES = os.path.join(ROOT, 'samples')
OUT = r'D:\dev\work\out'


def sess(path, threads=1):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])


def faces_from_samples(limit_per_img=8):
    det = Detector()
    items = []
    for name in ('image_T1.jpg', 'image_F1.jpg', 'image_F2.jpg'):
        img = cv2.imread(os.path.join(SAMPLES, name))
        for d in det.detect(img)[:limit_per_img]:
            items.append((name, align(img, d['kps']), d))
    p = os.path.join(SAMPLES, 'faces', 'office1.jpg')
    img = cv2.imread(p)
    for i, d in enumerate(det.detect(img)[:limit_per_img]):
        items.append(('office1_%d' % i, align(img, d['kps']), d))
    return det, items


def embed(path, aligned):
    s = sess(path)
    rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
    blob = ((rgb - 127.5) / 127.5).transpose(2, 0, 1)[None]
    v = s.run(None, {s.get_inputs()[0].name: blob})[0].reshape(-1)
    return v / (np.linalg.norm(v) + 1e-12)


def live_score(path, img, box):
    s = sess(path)
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = (x2 - x1) * 2.7, (y2 - y1) * 2.7
    nx1, ny1 = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
    nx2, ny2 = int(min(img.shape[1], cx + w / 2)), int(min(img.shape[0], cy + h / 2))
    patch = cv2.resize(img[ny1:ny2, nx1:nx2], (80, 80)).astype(np.float32)
    logits = s.run(None, {s.get_inputs()[0].name: patch.transpose(2, 0, 1)[None]})[0][0]
    e = np.exp(logits - logits.max())
    return float((e / e.sum())[1])


def eval_edgeface(items):
    base_path = os.path.join(VAR, 'edgeface', 'op17.onnx')
    base = [embed(base_path, a) for _, a, _ in items]
    M0 = np.array(base) @ np.array(base).T
    rows = []
    for f in sorted(os.listdir(os.path.join(VAR, 'edgeface'))):
        if not f.endswith('.onnx') or f == 'op17.onnx':
            continue
        p = os.path.join(VAR, 'edgeface', f)
        try:
            cur = [embed(p, a) for _, a, _ in items]
        except Exception as e:
            rows.append({'variant': f, 'error': str(e)[:100]})
            continue
        cos = [float(np.dot(b, c)) for b, c in zip(base, cur)]
        M1 = np.array(cur) @ np.array(cur).T
        rows.append({
            'variant': f, 'size_kb': round(os.path.getsize(p) / 1024, 1),
            'n': len(cos), 'cos_min': round(min(cos), 4), 'cos_mean': round(float(np.mean(cos)), 4),
            'cos_p5': round(float(np.percentile(cos, 5)), 4),
            'pair_max_abs_diff': round(float(np.max(np.abs(M0 - M1))), 4),
        })
        print('edgeface %-16s cos min=%.3f mean=%.3f p5=%.3f pairdev=%.3f'
              % (f, min(cos), np.mean(cos), np.percentile(cos, 5), np.max(np.abs(M0 - M1))), flush=True)
    return rows


def eval_minifas():
    base_path = os.path.join(VAR, 'minifas', 'op17.onnx')
    det = Detector()
    samples = []
    for name in ('image_T1.jpg', 'image_F1.jpg', 'image_F2.jpg'):
        img = cv2.imread(os.path.join(SAMPLES, name))
        for d in det.detect(img)[:3]:
            samples.append((name, img, d['bbox']))
    base = [live_score(base_path, img, b) for _, img, b in samples]
    rows = []
    for f in sorted(os.listdir(os.path.join(VAR, 'minifas'))):
        if not f.endswith('.onnx') or f == 'op17.onnx':
            continue
        p = os.path.join(VAR, 'minifas', f)
        try:
            cur = [live_score(p, img, b) for _, img, b in samples]
        except Exception as e:
            rows.append({'variant': f, 'error': str(e)[:100]})
            continue
        dev = [abs(a - b) for a, b in zip(base, cur)]
        agree = sum(1 for a, b in zip(base, cur) if (a >= 0.5) == (b >= 0.5))
        rows.append({'variant': f, 'size_kb': round(os.path.getsize(p) / 1024, 1),
                     'n': len(dev), 'dev_mean': round(float(np.mean(dev)), 4),
                     'dev_max': round(float(np.max(dev)), 4), 'agree': agree})
        print('minifas %-16s dev mean=%.4f max=%.4f agree=%d/%d'
              % (f, np.mean(dev), np.max(dev), agree, len(dev)), flush=True)
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    det, items = faces_from_samples()
    print('faces for identity eval:', len(items))
    res = {'edgeface': eval_edgeface(items), 'minifas': eval_minifas()}
    with open(os.path.join(OUT, 'acc.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print('saved', os.path.join(OUT, 'acc.json'))


if __name__ == '__main__':
    main()