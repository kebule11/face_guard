"""INT8 与 FP32 的精度对比：同一批对齐脸、同一批活体块上逐项比较。"""
import glob
import json
import os

import cv2
import numpy as np
import onnxruntime as ort

import pipeline as P

M = 'G:/dev/models'
FINAL = os.path.join(M, 'onnx_int8', 'final')
SAMPLES = os.path.join(M, 'samples')


def sess(p):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    return ort.InferenceSession(p, so, providers=['CPUExecutionProvider'])


def l2(v):
    return v / np.linalg.norm(v)


def main():
    det = P.Detector()
    rec32 = sess(os.path.join(M, 'onnx', 'edgeface_xxs_op17.onnx'))
    rec8 = sess(os.path.join(FINAL, 'edgeface_xxs_int8.onnx'))
    liv32 = sess(os.path.join(M, 'onnx', 'minifasnetv2_op17.onnx'))
    liv8 = sess(os.path.join(FINAL, 'minifasnetv2_int8.onnx'))

    paths = sorted(glob.glob(os.path.join(SAMPLES, '*.jpg'))) + sorted(glob.glob(os.path.join(SAMPLES, 'faces', '*.jpg')))
    faces, livs, tags = [], [], []
    for p in paths:
        img = cv2.imread(p)
        for f in det.detect(img):
            al = P.align(img, f['kps'])
            rgb = cv2.cvtColor(al, cv2.COLOR_BGR2RGB).astype(np.float32)
            faces.append(np.transpose((rgb - 127.5) / 127.5, (2, 0, 1))[None])
            x1, y1, x2, y2 = f['bbox']
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            w, h = (x2 - x1) * 2.7, (y2 - y1) * 2.7
            nx1, ny1 = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
            nx2, ny2 = int(min(img.shape[1], cx + w / 2)), int(min(img.shape[0], cy + h / 2))
            patch = cv2.resize(img[ny1:ny2, nx1:nx2], (80, 80)).astype(np.float32)
            livs.append(np.transpose(patch, (2, 0, 1))[None])
            tags.append(os.path.basename(p))
    print('faces=%d' % len(faces), flush=True)

    e32 = np.array([l2(rec32.run(None, {'input': f})[0][0]) for f in faces])
    e8 = np.array([l2(rec8.run(None, {'input': f})[0][0]) for f in faces])
    cos = (e32 * e8).sum(1)
    s32, s8 = e32 @ e32.T, e8 @ e8.T
    print('识别嵌入  FP32 vs INT8 余弦: min=%.4f mean=%.4f  p5=%.4f' % (
        cos.min(), cos.mean(), float(np.percentile(cos, 5))), flush=True)
    print('两两相似度矩阵最大绝对偏差: %.4f' % float(np.abs(s32 - s8).max()), flush=True)

    p32, p8 = [], []
    for f in livs:
        a = liv32.run(None, {'input': f})[0][0]
        b = liv8.run(None, {'input': f})[0][0]
        pa = np.exp(a - a.max()) / np.exp(a - a.max()).sum()
        pb = np.exp(b - b.max()) / np.exp(b - b.max()).sum()
        p32.append(float(pa[1]))
        p8.append(float(pb[1]))
    d = np.abs(np.array(p32) - np.array(p8))
    print('活体 real_score 偏差: mean=%.4f max=%.4f  判定一致率=%d/%d' % (
        d.mean(), d.max(), int(((np.array(p32) > 0.5) == (np.array(p8) > 0.5)).sum()), len(d)), flush=True)

    out = {
        'faces': len(faces),
        'rec_cosine': {'min': round(float(cos.min()), 4), 'mean': round(float(cos.mean()), 4),
                       'p5': round(float(np.percentile(cos, 5)), 4)},
        'rec_matrix_maxdiff': round(float(np.abs(s32 - s8).max()), 4),
        'liv_real_dev': {'mean': round(float(d.mean()), 4), 'max': round(float(d.max()), 4)},
        'liv_agree': [int(((np.array(p32) > 0.5) == (np.array(p8) > 0.5)).sum()), len(d)],
        'liv_scores_fp32': [round(x, 3) for x in p32],
        'liv_scores_int8': [round(x, 3) for x in p8],
    }
    with open(os.path.join(FINAL, 'accuracy.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    main()