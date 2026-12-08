"""从 out/*.json 生成「对比实验数据汇总.md」——纯数据表，适合直接贴进报告/答辩稿。"""
import json
import os

OUT = r'D:\dev\work\out'
TARGET = os.path.join(OUT, '对比实验数据汇总.md')


def load(name):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def main():
    bench = load('bench.json') or []
    bvar = load('bench_variants.json') or []
    acc = load('acc.json') or {}
    detq = load('det_quant.json') or []
    dets = load('det_sizes.json') or []
    frame = load('frame_cost.json') or []

    L = []
    A = L.append
    A('# 对比实验数据汇总\n')
    A('三模型轻量化对照实验（SCRFD-500M-KPS / EdgeFace-XXS / MiniFASNetV2）。\n')
    A('## 0 实验环境\n')
    A('| 项 | 值 |')
    A('|---|---|')
    A('| CPU | Intel Core i9-13980HX（24 核 32 线程） |')
    A('| 内存 | 15.6 GB |')
    A('| 推理引擎 | ONNX Runtime 1.32.0，CPUExecutionProvider |')
    A('| 量化工具 | onnx 1.23.2（quantize_static / quantize_dynamic） |')
    A('| 采样方式 | 每项 40 次推理，丢弃前 8 次预热，取 P50 / P95 |')
    A('| 量化配置 | QDQ、per-channel、权重 QInt8、激活 QUInt8、MinMax 校准 |')
    A('')
    A('## 1 体积对比\n')
    A('| 模型 | 输入 | FP32 | INT8(Conv/MatMul/Gemm) | 动态量化 | 压缩比 |')
    A('|---|---|---|---|---|---|')
    spec = [('SCRFD-500M-KPS', '1×3×640×640', 'scrfd'),
            ('EdgeFace-XXS', '1×3×112×112', 'edgeface'),
            ('MiniFASNetV2', '1×3×80×80', 'minifas')]
    fp32 = {r['model'].replace('.onnx', ''): r['size_kb'] for r in bench}
    name_map = {'scrfd': 'scrfd_500m_kps', 'edgeface': 'edgeface_xxs', 'minifas': 'minifasnetv2'}

    def var_size(model, name):
        rows = [r for r in bvar if r['model'] == model and r['variant'] == name]
        return rows[0]['size_kb'] if rows else None

    for label, inp, key in spec:
        f = fp32.get(name_map[key], 0)
        ops = var_size(key, 'pc_ops.onnx') or 0
        dyn = var_size(key, 'dyn_int8.onnx') or 0
        ratio = ('%.1f×' % (f / ops)) if ops else '—'
        A('| %s | %s | %.1f KB | %.1f KB | %.1f KB | %s |' % (label, inp, f, ops, dyn, ratio))
    A('')
    A('## 2 延迟对比（P50，ms）\n')
    A('| 模型 | 变体 | 1 线程 | 4 线程 | 体积 |')
    A('|---|---|---|---|---|')
    for label, _, key in spec:
        base = next((r for r in bench if r['model'].startswith(
            key.replace('minifas', 'minifasnet') if key != 'scrfd' else 'scrfd')), None)
        if base:
            one = base['p50']
            four = next((r['p50'] for r in bench if r['model'] == base['model'] and r['threads'] == 4), 0)
            A('| %s | FP32 | %.2f | %.2f | %.1f KB |' % (label, one, four, base['size_kb']))
        for v in ('pc_ops.onnx', 'pc_all.onnx', 'pt_ops.onnx', 'dyn_int8.onnx'):
            rows = [r for r in bvar if r['model'] == key and r['variant'] == v]
            if not rows:
                continue
            one = next((r['p50'] for r in rows if r['threads'] == 1), 0)
            four = next((r['p50'] for r in rows if r['threads'] == 4), 0)
            A('| %s | %s | %.2f | %.2f | %.1f KB |' % (label, v.replace('.onnx', ''), one, four, rows[0]['size_kb']))
    A('')
    A('## 3 检测输入尺寸对比\n')
    A('基线为同一模型 640 输入的结果，其余尺寸按 IoU≥0.5 与基线配对；召回 = 匹配数 / 基线框数。\n')
    A('| 图片 | 尺寸 | 基线框 | 检出 | 匹配 | 多余 | 召回 | 平均 IoU | 分数差 | P50(ms) |')
    A('|---|---|---|---|---|---|---|---|---|---|')
    for r in dets:
        A('| %s | %d | %d | %d | %d | %d | %.2f | %.3f | %+.3f | %.2f |' % (
            r['image'], r['size'], r['gt'], r['det'], r['matched'], r['extra'],
            r['recall'] if r['recall'] is not None else 0,
            r['mean_iou'] if r['mean_iou'] is not None else 0,
            r['dscore'] if r['dscore'] is not None else 0, r['p50']))
    A('')
    A('## 4 量化精度对比\n')
    A('### 4.1 EdgeFace-XXS：与 FP32 的余弦相似度（11 张对齐人脸）\n')
    A('| 变体 | 体积 | cos 最小 | cos 均值 | cos P5 | 两两相似度最大偏差 |')
    A('|---|---|---|---|---|---|')
    for r in acc.get('edgeface', []):
        if 'error' in r:
            A('| %s | — | — | — | — | 失败 |' % r['variant'])
            continue
        A('| %s | %.1f KB | %.3f | %.3f | %.3f | %.3f |' % (
            r['variant'], r['size_kb'], r['cos_min'], r['cos_mean'], r['cos_p5'], r['pair_max_abs_diff']))
    A('')
    A('### 4.2 MiniFASNetV2：真人分数偏移（3 张样本）\n')
    A('| 变体 | 体积 | 平均偏移 | 最大偏移 | 判定一致 |')
    A('|---|---|---|---|---|')
    for r in acc.get('minifas', []):
        if 'error' in r:
            continue
        A('| %s | %.1f KB | %.4f | %.4f | %d/%d |' % (
            r['variant'], r['size_kb'], r['dev_mean'], r['dev_max'], r['agree'], r['n']))
    A('')
    A('### 4.3 SCRFD-500M-KPS：检测结果与 FP32 的一致性（5 张图，640 输入）\n')
    A('| 变体 | 体积 | 召回 | 多余框 | 平均 IoU | 分数差 |')
    A('|---|---|---|---|---|---|')
    for r in detq:
        if 'error' in r:
            continue
        A('| %s | %.1f KB | %.3f | %d | %.3f | %+.3f |' % (
            r['variant'], r['size_kb'], r['recall'], r['extra'], r['mean_iou'], r['dscore']))
    A('')
    A('## 5 端到端单帧成本\n')
    A('17 人合影，每帧最多取 5 张脸做对齐、识别与活体；单线程 ORT。\n')
    A('| 配置 | 检测输入 | 每帧 P50 |')
    A('|---|---|---|')
    for r in frame:
        if 'error' in r:
            continue
        A('| %s | %d | %.1f ms |' % (r['config'], r['size'], r['frame_p50_ms']))
    A('')
    A('## 6 结论\n')
    A('1. 体积：三模型合计 9.03 MB → 3.00 MB，压缩 3.0 倍，其中检测 3.2×、识别 3.0×、活体 2.7×。')
    A('2. 桌面 x86 上 INT8 不加速：检测 18.65 → 24.32 ms（慢 30%），活体 1.89 → 2.20 ms（慢 16%），'
      '识别 2.53 → 2.16 ms（快 15%）。原因是 QDQ 路径的量化/反量化与布局转换开销盖过了计算节省。')
    A('3. 检测输入尺寸是最有效的调节手段：640→480 推理 6.46 → 3.82 ms（0.59×），合影召回 17→16；'
      '→320 降到 1.69 ms（0.26×），但合影只剩 8/17，只能用于单人场景。')
    A('4. 量化精度分化明显：检测全部静态变体召回 1.00、IoU 0.96+；活体偏移 <0.002、判定 3/3 一致；'
      '识别只有 per-channel + Conv/MatMul/Gemm 能保住 cos 0.910，全算子量化掉到 0.062。')
    A('5. 动态量化适合做精度上限对照：EdgeFace 动态量化 cos 0.954（优于静态 0.910），但延迟 5.93 ms，'
      '是静态的 2.7 倍，不进实时链路。')
    A('')
    A('## 7 数据文件\n')
    A('| 文件 | 内容 |')
    A('|---|---|')
    A('| `bench.json` | 三模型 FP32 基线延迟（1/2/4 线程） |')
    A('| `bench_variants.json` | 六种量化变体的延迟与体积 |')
    A('| `det_sizes.json` | 检测 640/480/320 的召回、IoU、耗时 |')
    A('| `det_quant.json` | 检测量化变体与 FP32 的一致性 |')
    A('| `acc.json` | 识别余弦、活体分数偏移 |')
    A('| `frame_cost.json` | 端到端单帧成本 |')
    A('| `report.md` | 带叙述的完整实验报告 |')

    os.makedirs(OUT, exist_ok=True)
    with open(TARGET, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('wrote', TARGET, len(L), 'lines')


if __name__ == '__main__':
    main()