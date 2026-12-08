"""桌面端三模型流水线：SCRFD-500M-KPS 检测 -> 五点对齐 -> EdgeFace-XXS 特征 + MiniFASNetV2 活体。"""
import os
import time

import cv2
import numpy as np
import onnxruntime as ort

MODELS = r'D:\dev\models'
DET = os.path.join(MODELS, 'insightface', 'scrfd_500m_kps.onnx')
REC = os.path.join(MODELS, 'onnx', 'edgeface_xxs.onnx')
LIV = os.path.join(MODELS, 'onnx', 'minifasnetv2.onnx')

ARC_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                         [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)

STRIDES = (8, 16, 32)
NUM_ANCHORS = 2


def session(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    return ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])


def distance2bbox(points, distance):
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def distance2kps(points, distance):
    out = []
    for i in range(0, distance.shape[1], 2):
        out.append(points[:, 0] + distance[:, i])
        out.append(points[:, 1] + distance[:, i + 1])
    return np.stack(out, axis=-1)


def nms(dets, thresh=0.4):
    x1, y1, x2, y2, s = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = s.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou <= thresh]
    return keep


class Detector:
    def __init__(self, path=DET, size=640, thresh=0.5):
        self.sess = session(path)
        self.size = size
        self.thresh = thresh

    def detect(self, img):
        h0, w0 = img.shape[:2]
        im = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        scale = min(self.size / h0, self.size / w0)
        nh, nw = int(h0 * scale), int(w0 * scale)
        im[:nh, :nw] = cv2.resize(img, (nw, nh))
        blob = cv2.dnn.blobFromImage(im, 1.0 / 128, (self.size, self.size), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.sess.run(None, {self.sess.get_inputs()[0].name: blob})

        scores, bboxes, kpss = [], [], []
        fmc = len(STRIDES)
        for i, stride in enumerate(STRIDES):
            sc = outs[i].reshape(-1)
            bb = outs[i + fmc].reshape(-1, 4) * stride
            kp = outs[i + 2 * fmc].reshape(-1, 10) * stride
            hh, ww = self.size // stride, self.size // stride
            centers = np.stack(np.mgrid[:hh, :ww][::-1], axis=-1).astype(np.float32).reshape(-1, 2) * stride
            centers = np.stack([centers] * NUM_ANCHORS, axis=1).reshape(-1, 2)
            pos = np.where(sc >= self.thresh)[0]
            if pos.size == 0:
                continue
            bboxes.append(distance2bbox(centers[pos], bb[pos]))
            kpss.append(distance2kps(centers[pos], kp[pos]))
            scores.append(sc[pos])
        if not bboxes:
            return []
        bboxes = np.vstack(bboxes) / scale
        kpss = np.vstack(kpss) / scale
        scores = np.concatenate(scores)
        dets = np.hstack([bboxes, scores[:, None]])
        keep = nms(dets)
        return [{'bbox': bboxes[k], 'kps': kpss[k], 'score': float(scores[k])} for k in keep]


class Recognizer:
    def __init__(self, path=REC):
        self.sess = session(path)

    def embed(self, aligned112):
        blob = cv2.cvtColor(aligned112, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = (blob - 127.5) / 127.5
        blob = np.transpose(blob, (2, 0, 1))[None]
        out = self.sess.run(None, {self.sess.get_inputs()[0].name: blob})[0][0]
        return out / np.linalg.norm(out)


class Liveness:
    def __init__(self, path=LIV, scale=2.7, size=80):
        self.sess = session(path)
        self.scale = scale
        self.size = size

    def predict(self, img, bbox):
        x1, y1, x2, y2 = bbox[:4]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = (x2 - x1) * self.scale, (y2 - y1) * self.scale
        nx1 = int(max(0, cx - w / 2)); ny1 = int(max(0, cy - h / 2))
        nx2 = int(min(img.shape[1], cx + w / 2)); ny2 = int(min(img.shape[0], cy + h / 2))
        patch = img[ny1:ny2, nx1:nx2]
        patch = cv2.resize(patch, (self.size, self.size))
        blob = patch.astype(np.float32)
        blob = np.transpose(blob, (2, 0, 1))[None]
        logits = self.sess.run(None, {self.sess.get_inputs()[0].name: blob})[0][0]
        e = np.exp(logits - logits.max())
        p = e / e.sum()
        return {'logits': logits.tolist(), 'probs': p.tolist(), 'real_score': float(p[1])}


def align(img, kps):
    m = cv2.estimateAffinePartial2D(kps.reshape(5, 2).astype(np.float32), ARC_TEMPLATE, method=cv2.LMEDS)[0]
    return cv2.warpAffine(img, m, (112, 112), borderValue=0.0)


def run(img_path, det, rec, liv, verbose=True):
    img = cv2.imread(img_path)
    t0 = time.time()
    faces = det.detect(img)
    t1 = time.time()
    res = []
    for f in faces:
        aligned = align(img, f['kps'])
        emb = rec.embed(aligned)
        live = liv.predict(img, f['bbox'])
        res.append({'bbox': f['bbox'].tolist(), 'score': f['score'], 'emb': emb, 'live': live})
    t2 = time.time()
    if verbose:
        print('== %s  faces=%d  det=%.1fms  rec+live=%.1fms' % (os.path.basename(img_path), len(faces), (t1 - t0) * 1000, (t2 - t1) * 1000))
        for r in res:
            print('   bbox=%s det_score=%.3f  real_score=%.3f  probs=%s' % (
                [round(v, 1) for v in r['bbox']], r['score'], r['live']['real_score'],
                [round(p, 3) for p in r['live']['probs']]))
    return res


if __name__ == '__main__':
    det, rec, liv = Detector(), Recognizer(), Liveness()
    base = os.path.join(MODELS, 'samples')
    files = [os.path.join(base, n) for n in ('image_T1.jpg', 'image_F1.jpg', 'image_F2.jpg')]
    files += [os.path.join(base, 'faces', n) for n in ('face0.jpg', 'office1.jpg')]
    embs = {}
    for f in files:
        r = run(f, det, rec, liv)
        if r:
            embs[os.path.basename(f)] = r[0]['emb']
    print('\n-- cosine similarity --')
    names = list(embs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            print('   %-14s vs %-14s : %+.3f' % (names[i], names[j], float(embs[names[i]] @ embs[names[j]])))