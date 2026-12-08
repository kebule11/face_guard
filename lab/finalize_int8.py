"""生成最终 INT8 模型（只量化 Conv/MatMul/Gemm），并做端到端精度与延迟对比。"""
import glob
import json
import os
import statistics
import time

import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

import pipeline as P

M = 'G:/dev/models'
FINAL = os.path.join(M, 'onnx_int8', 'final')
os.makedirs(FINAL, exist_ok=True)
SAMPLES = os.path.join(M, 'samples')

SOURCES = {
    'det': ('G:/dev/models/insightface/scrfd_500m_kps_op17.onnx', 'scrfd_500m_kps_int8.onnx'),
    'rec': ('G:/dev/models/onnx/edgeface_xxs_op17.onnx', 'edgeface_xxs_int8.onnx'),
    'liv': ('G:/dev/models/onnx/minifasnetv2_op17.onnx', 'minifasnetv2_int8.onnx'),
}
OP_TYPES = ['Conv', 'MatMul', 'Gemm']


def sess(p, threads=4):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    return ort.InferenceSession(p, so, providers=['CPUExecutionProvider'])


class R(CalibrationDataReader):
    def __init__(self, feeds, name):
        self.feeds, self.name, self.i = feeds, name, 0

    def get_next(self):
        if self.i >= len(self.feeds):
            return None
        self.i += 1
        return {self.name: self.feeds[self.i - 1]}


def letterbox(img):
    h0, w0 = img.shape[:2]
    im = np.zeros((640, 640, 3), np.uint8)
    s = min(640 / h0, 640 / w0)
    im[:int(h0 * s), :int(w0 * s)] = cv2.resize(img, (int(w0 * s), int(h0 * s)))
    return cv2.dnn.blobFromImage(im, 1.0 / 128, (640, 640), (127.5, 127.5, 127.5), swapRB=True), s


def collect():
    det = P.Detector()
    images = [cv2.imread(p) for p in glob.glob(os.path.join(SAMPLES, '*.jpg'))]
    images += [cv2.imread(p) for p in glob.glob(os.path.join(SAMPLES, 'faces', '*.jpg'))]
    images = [i for i in images if i is not None]
    c = {'det': [], 'rec': [], 'liv': []}
    for img in images:
        blob, _ = letterbox(img)
        c['det'].append(blob)
        for f in det.detect(img):
            al = P.align(img, f['kps'])
            rgb = cv2.cvtColor(al, cv2.COLOR_BGR2RGB).astype(np.float32)
            c['rec'].append(np.transpose((rgb - 127.5) / 127.5, (2, 0, 1))[None])
            x1, y1, x2, y2 = f['bbox']
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            w, h = (x2 - x1) * 2.7, (y2 - y1) * 2.7
            nx1, ny1 = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
            nx2, ny2 = int(min(img.shape[1], cx + w / 2)), int(min(img.shape[0], cy + h / 2))
            patch = cv2.resize(img[ny1:ny2, nx1:nx2], (80, 80)).astype(np.float32)
            c['liv'].append(np.transpose(patch, (2, 0, 1))[None])
    return c


def bench(path, name, feed, n=100):
    s = sess(path)
    for _ in range(10):
        s.run(None, {name: feed})
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        s.run(None, {name: feed})
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    return round(ts[len(ts) // 2], 3), round(ts[int(len(ts) * 0.95)], 3)


def l2(v):
    return v / np.linalg.norm(v)


def main():
    c = collect()
    print('calib det=%d rec=%d liv=%d' % (len(c['det']), len(c['rec']), len(c['liv'])), flush=True)
    for key, (src, dst_name) in SOURCES.items():
        dst = os.path.join(FINAL, dst_name)
        s = sess(src)
        quantize_static(src, dst, R(c[key], s.get_inputs()[0].name), quant_format=QuantFormat.QDQ,
                        per_channel=True, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
                        op_types_to_quantize=OP_TYPES)
        print('  %-26s %6.1f KB -> %6.1f KB' % (dst_name, os.path.getsize(src) / 1024, os.path.getsize(dst) / 1024), flush=True)

    report = {'models': {}, 'latency_ms': {}, 'accuracy': {}}
    for key, (src, dst_name) in SOURCES.items():
        report['models'][key] = {
            'fp32_kb': round(os.path.getsize(src) / 1024, 1),
            'int8_kb': round(os.path.getsize(os.path.join(FINAL, dst_name)) / 1024, 1),
        }
        s = sess(src)
        iname = s.get_inputs()[0].name
        p50, p95 = bench(src, iname, c[key][0])
        q50, q95 = bench(os.path.join(FINAL, dst_name), iname, c[key][0])
        report['latency_ms'][key] = {'fp32_p50': p50, 'fp32_p95': p95, 'int8_p50': q50, 'int8_p95': q95}
        print('  %-6s FP32 P50=%.2f/%.2f  INT8 P50=%.2f/%.2f' % (key, p50, p95, q50, q95), flush=True)

    # 端到端：检测数量 + 真人分 + 余弦相似度矩阵
    end2end = {}
    det_fp = P.Detector(os.path.join(M, 'insightface', 'scrfd_500m_kps_op17.onnx'))
    det_q = P.Detector(os.path.join(FINAL, 'scrfd_500m_kps_int8.onnx'))
    liv_q = P.Liveness(os.path.join(FINAL, 'minifasnetv2_int8.onnx'))
    rec_fp = P.Recognizer(os.path.join(M, 'onnx', 'edgeface_xxs_op17.onnx'))
    rec_q = P.Recognizer(os.path.join(FINAL, 'edgeface_xxs_int8.onnx'))
    for path in sorted(glob.glob(os.path.join(SAMPLES, '*.jpg'))):
        img = cv2.imread(path)
        fa, fq = det_fp.detect(img), det_q.detect(img)
        name = os.path.basename(path)
        e = {'fp32_faces': len(fa), 'int8_faces': len(fq)}
        if fa and fq:
            al = P.align(img, fq[0]['kps'])
            e['cos_int8_vs_fp32'] = round(float(l2(rec_fp.embed(al)) @ l2(rec_q.embed(al))), 4)
            e['real_score_int8'] = round(liv_q.predict(img, fq[0]['bbox'])['real_score'], 4)
        end2end[name] = e
        print('  %-16s %s' % (name, e), flush=True)
    report['accuracy']['end2end'] = end2end

    # INT8 自身的一致性：同一批对齐脸两两相似度（用于挑阈值）
    embs = [l2(rec_q.embed(P.align(cv2.imread(p), det_q.detect(cv2.imread(p))[0]['kps'])))
            for p in sorted(glob.glob(os.path.join(SAMPLES, '*.jpg')))]
    sim = np.round(np.array([[float(a @ b) for b in embs] for a in embs]), 3).tolist()
    report['accuracy']['int8_self_sim'] = sim
    print('  INT8 相似度矩阵:', sim, flush=True)

    with open(os.path.join(FINAL, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print('saved metrics.json')


if __name__ == '__main__':
    main()