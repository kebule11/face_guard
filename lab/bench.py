"""延迟基准：对若干 ONNX 跑 P50/P95（可指定线程数与输入尺寸）。

用法：
    python bench.py                      # 默认扫 models 下所有模型
    python bench.py --threads 1 2 4
"""
import argparse
import json
import os
import time

import numpy as np
import onnxruntime as ort

ROOT = r'D:\dev\models'


def make_session(path, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])


def bench(path, in_shape, threads, n=40, warm=8):
    sess = make_session(path, threads)
    name = sess.get_inputs()[0].name
    x = np.random.rand(*in_shape).astype(np.float32)
    for _ in range(warm):
        sess.run(None, {name: x})
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        sess.run(None, {name: x})
        ts.append((time.perf_counter() - t) * 1000.0)
    ts = np.array(ts)
    return {
        'p50': round(float(np.percentile(ts, 50)), 2),
        'p95': round(float(np.percentile(ts, 95)), 2),
        'mean': round(float(ts.mean()), 2),
    }


def shape_of(path, default_hw=640):
    """按模型输入维度决定喂多大的张量（动态 H/W 时用 default_hw）。"""
    sess = make_session(path, 1)
    shp = sess.get_inputs()[0].shape
    out = []
    for i, d in enumerate(shp):
        if isinstance(d, int) and d > 0:
            out.append(d)
        elif i == 0:
            out.append(1)
        else:
            out.append(default_hw)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--threads', nargs='+', type=int, default=[1, 2, 4])
    ap.add_argument('--size', type=int, default=640, help='检测模型的输入边长')
    ap.add_argument('--json', default='D:\\dev\\work\\out\\bench.json')
    args = ap.parse_args()

    targets = []
    for rel in ('insightface/scrfd_500m_kps.onnx', 'onnx/scrfd_500m_kps.onnx',
                'onnx/edgeface_xxs.onnx', 'onnx/minifasnetv2.onnx'):
        p = os.path.join(ROOT, *rel.split('/'))
        if os.path.exists(p):
            targets.append(p)
    extra = os.path.join(ROOT, 'onnx_int8')
    if os.path.isdir(extra):
        for f in sorted(os.listdir(extra)):
            if f.endswith('.onnx'):
                targets.append(os.path.join(extra, f))

    rows = []
    for p in targets:
        shp = shape_of(p, args.size)
        for th in args.threads:
            r = bench(p, shp, th)
            row = {'model': os.path.basename(p), 'size_kb': round(os.path.getsize(p) / 1024, 1),
                   'threads': th, 'input': shp, **r}
            rows.append(row)
            print('%-34s %6.1fKB thr=%d %-16s p50=%7.2f p95=%7.2f' % (
                row['model'], row['size_kb'], th, str(shp), r['p50'], r['p95']), flush=True)

    os.makedirs(os.path.dirname(args.json), exist_ok=True)
    with open(args.json, 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print('saved', args.json)


if __name__ == '__main__':
    main()