#!/usr/bin/env python3
"""一键验证：模型侧 + 工程侧（都不需要手机）。

用法:
  D:/dev/ml-venv/Scripts/python.exe D:/dev/work/verify_all.py
"""
import json
import os
import sys
import zipfile

import cv2
import numpy as np
import onnx

sys.path.insert(0, r"D:\dev\work")
import pipeline as P  # noqa: E402

MODELS = r"D:\dev\models"
SAMPLES = os.path.join(MODELS, "samples")
APK = r"D:\dev\faceguard\app\build\outputs\apk\debug\app-debug.apk"
ASSETS = r"D:\dev\faceguard\engine\src\main\assets\models"

VARIANTS = {
    "scrfd": (r"D:\dev\models\insightface\scrfd_500m_kps.onnx", r"D:\dev\models\variants\scrfd\pc_ops.onnx"),
    "edgeface": (r"D:\dev\models\onnx\edgeface_xxs.onnx", r"D:\dev\models\variants\edgeface\pc_ops.onnx"),
    "minifas": (r"D:\dev\models\onnx\minifasnetv2.onnx", r"D:\dev\models\variants\minifas\pc_ops.onnx"),
}

rows = []


def check(name, ok, detail):
    rows.append((name, "PASS" if ok else "FAIL", detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def cos(a, b):
    a = a.reshape(-1).astype(np.float32)
    b = b.reshape(-1).astype(np.float32)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def io(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main():
    section("1. 模型文件")
    for name, (fp32, int8) in VARIANTS.items():
        for tag, path in (("fp32", fp32), ("int8", int8)):
            ok = os.path.exists(path)
            size = os.path.getsize(path) if ok else 0
            check(f"{name}_{tag} 存在", ok and size > 100_000, f"{path} ({size/1024:.1f} KB)")

    section("2. ONNX 输入/输出形状（与 Kotlin 解码假设是否一致）")
    for name, (fp32, _) in VARIANTS.items():
        m = onnx.load(fp32)
        ins = [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in m.graph.input]
        outs = [(o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]) for o in m.graph.output]
        check(f"{name} 输入形状", len(ins) == 1, f"{ins}")
        if name == "scrfd":
            ndim = len(outs[0][1])
            check("scrfd 输出是二维 [N,C]", ndim == 2, f"共 {len(outs)} 个输出，首个 {outs[0][1]}")
        print(f"      输出样例: {outs[:3]}{' ...' if len(outs) > 3 else ''}")

    section("3. 检测（fp32 vs int8）")
    imgs = {}
    for tag in ("image_T1", "image_F1", "image_F2"):
        p = os.path.join(SAMPLES, f"{tag}.jpg")
        if os.path.exists(p):
            imgs[tag] = cv2.imread(p)
    office = os.path.join(SAMPLES, "faces", "office1.jpg")
    if os.path.exists(office):
        imgs["office1"] = cv2.imread(office)

    det32 = P.Detector(VARIANTS["scrfd"][0])
    det8 = P.Detector(VARIANTS["scrfd"][1])
    det_results = {}
    for tag, img in imgs.items():
        a = det32.detect(img)
        b = det8.detect(img)
        ious = []
        for d in a:
            best = max([io(d["bbox"], e["bbox"]) for e in b], default=0.0)
            ious.append(best)
        det_results[tag] = {"fp32": len(a), "int8": len(b), "iou": float(np.mean(ious)) if ious else 0.0}
        expect = 17 if tag == "office1" else 1
        ok = len(a) == expect and len(b) >= max(0, expect - (2 if tag == "office1" else 0))
        check(f"检测 {tag}", ok, f"fp32={len(a)} int8={len(b)} 平均IoU={det_results[tag]['iou']:.3f}（期望 {expect}）")

    section("4. 活体（真人 vs 假体）")
    liv32 = P.Liveness(VARIANTS["minifas"][0])
    liv8 = P.Liveness(VARIANTS["minifas"][1])
    rec32 = P.Recognizer(VARIANTS["edgeface"][0])
    rec8 = P.Recognizer(VARIANTS["edgeface"][1])
    liv_rows = {}
    for tag in ("image_T1", "image_F1", "image_F2"):
        img = imgs[tag]
        d = det32.detect(img)
        if not d:
            check(f"活体 {tag}", False, "没检到脸")
            continue
        box = d[0]["bbox"]
        s32 = float(liv32.predict(img, box)["real_score"])
        s8 = float(liv8.predict(img, box)["real_score"])
        liv_rows[tag] = (s32, s8)
        expect_live = tag == "image_T1"
        ok = (s32 > 0.5) == expect_live and abs(s32 - s8) < 0.15
        check(f"活体 {tag}", ok, f"fp32={s32:.3f} int8={s8:.3f} 期望={'真人' if expect_live else '假体'}")

    section("5. 识别嵌入（fp32 vs int8 余弦）")
    coss = []
    for tag in ("image_T1", "image_F1", "image_F2"):
        img = imgs[tag]
        d = det32.detect(img)
        if not d:
            continue
        from pipeline import align  # 若提供对齐函数
        aligned = align(img, d[0]["kps"])
        e32 = rec32.embed(aligned)
        e8 = rec8.embed(aligned)
        c = cos(e32, e8)
        coss.append(c)
        check(f"识别 {tag} 余弦", c > 0.80, f"{c:.4f}")

    section("6. APK")
    if os.path.exists(APK):
        size = os.path.getsize(APK)
        check("APK 存在", size > 20_000_000, f"{APK} ({size/1024/1024:.1f} MB)")
        with zipfile.ZipFile(APK) as z:
            names = z.namelist()
            onnx_names = [n for n in names if n.endswith(".onnx")]
            check("APK 内含 6 个模型", len(onnx_names) == 6, f"{sorted(os.path.basename(n) for n in onnx_names)}")
            check("APK 仅含 arm64-v8a", not any("arm64-v8a" not in n for n in names if n.startswith("lib/")),
                  f"lib 条目 {sum(1 for n in names if n.startswith('lib/'))} 个")
            dex = b"".join(z.read(n) for n in names if n.startswith("classes") and n.endswith(".dex"))
            check("APK 含 BUILD_TAG", b"fg-2026-12-01" in dex, "fg-2026-12-01")
            manifest = z.read("AndroidManifest.xml")
            svc = "com.faceguard.engine.EngineService".encode("utf-16-le") in manifest
            proc = ":engine".encode("utf-16-le") in manifest
            check("APK 声明 :engine 服务", svc and proc, f"service={svc} process={proc}")
    else:
        check("APK 存在", False, f"缺少 {APK}，先跑 gradlew assembleDebug")

    section("7. assets 与 variants 一致性")
    pairs = [
        ("scrfd_500m_kps_fp32.onnx", VARIANTS["scrfd"][0]),
        ("scrfd_500m_kps_int8.onnx", VARIANTS["scrfd"][1]),
        ("edgeface_xxs_fp32.onnx", VARIANTS["edgeface"][0]),
        ("edgeface_xxs_int8.onnx", VARIANTS["edgeface"][1]),
        ("minifasnetv2_fp32.onnx", VARIANTS["minifas"][0]),
        ("minifasnetv2_int8.onnx", VARIANTS["minifas"][1]),
    ]
    for asset_name, src in pairs:
        a = os.path.join(ASSETS, asset_name)
        same = os.path.exists(a) and os.path.getsize(a) == os.path.getsize(src)
        check(f"assets/{asset_name}", same, f"{os.path.getsize(a) if os.path.exists(a) else 0} vs {os.path.getsize(src)}")

    fails = [r for r in rows if r[1] == "FAIL"]
    print("\n" + "=" * 72)
    print(f"合计 {len(rows)} 项，通过 {len(rows) - len(fails)}，失败 {len(fails)}")
    for name, status, detail in fails:
        print(f"  FAIL {name}: {detail}")
    with open(r"D:\dev\work\out\verify.json", "w", encoding="utf-8") as f:
        json.dump([{"name": n, "status": s, "detail": d} for n, s, d in rows], f, ensure_ascii=False, indent=2)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())