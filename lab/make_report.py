"""把 out/ 下的各份 JSON 汇总成 report.md（表格 + 结论）。"""
import json
import os

OUT = r'D:\dev\work\out'


def load(name, default):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        return default
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def main():
    bench = load('bench.json', [])
    bvar = load('bench_variants.json', [])
    acc = load('acc.json', {})
    detq = load('det_quant.json', [])
    dets = load('det_sizes.json', [])
    frame = load('frame_cost.json', [])

    L = []
    L.append('# 三模型轻量化实验汇报\n')
    L.append('全部数据在本机 CPU（i9-13980HX，ONNX Runtime 1.32.0，CPUExecutionProvider）上测得，'
             '每项取 30 次推理的 P50；INT8 为 QDQ 静态量化（per-channel，权重 QInt8、激活 QUInt8），'
             '除非特别说明，量化只作用于 Conv/MatMul/Gemm。\n')

    # 1 基线
    L.append('## 1 体积与压缩比\n')
    L.append('| 模型 | 用途 | 输入 | FP32 | INT8（pc_ops） | 压缩比 |')
    L.append('|---|---|---|---|---|---|')
    spec = [('SCRFD-500M-KPS', '检测 + 五点', '1×3×640×640', 'scrfd'),
            ('EdgeFace-XXS', '识别', '1×3×112×112', 'edgeface'),
            ('MiniFASNetV2', '活体', '1×3×80×80', 'minifas')]
    name_map = {'scrfd': 'scrfd_500m_kps.onnx', 'edgeface': 'edgeface_xxs.onnx',
                'minifas': 'minifasnetv2.onnx'}
    fp32_size = {}
    for r in bench:
        fp32_size[r['model'].replace('.onnx', '')] = r['size_kb']
    int8_size = {}
    for r in bvar:
        if r['variant'] == 'pc_ops.onnx':
            int8_size[r['model']] = r['size_kb']
    for name, use, inp, key in spec:
        f = fp32_size.get(name_map[key].replace('.onnx', ''), 0)
        i = int8_size.get(key, 0)
        ratio = ('%.1f×' % (f / i)) if i else '—'
        L.append('| %s | %s | %s | %.1f KB | %.1f KB | %s |' % (name, use, inp, f, i, ratio))
    L.append('')

    # 2 延迟
    L.append('## 2 单模型延迟（P50，ms）\n')
    L.append('| 模型 | 变体 | 1 线程 | 4 线程 | 体积 |')
    L.append('|---|---|---|---|---|')
    for model, label in (('scrfd', 'SCRFD'), ('edgeface', 'EdgeFace'), ('minifas', 'MiniFAS')):
        base = next((r for r in bench if r['model'].startswith(model.replace('minifas', 'minifasnet'))), None)
        if base:
            L.append('| %s | FP32 | %.2f | %.2f | %.1f KB |' % (
                label, base['p50'], next((r['p50'] for r in bench if r['model'] == base['model'] and r['threads'] == 4), 0),
                base['size_kb']))
        for v in ('pc_ops.onnx', 'pc_all.onnx', 'pt_ops.onnx', 'dyn_int8.onnx'):
            rows = [r for r in bvar if r['model'] == model and r['variant'] == v]
            if not rows:
                continue
            one = next((r['p50'] for r in rows if r['threads'] == 1), 0)
            four = next((r['p50'] for r in rows if r['threads'] == 4), 0)
            L.append('| %s | %s | %.2f | %.2f | %.1f KB |' % (label, v.replace('.onnx', ''), one, four, rows[0]['size_kb']))
    L.append('')

    # 3 检测输入尺寸
    L.append('## 3 检测输入尺寸的取舍\n')
    L.append('基线为同一模型 640 输入的结果，其余尺寸按 IoU≥0.5 与基线配对。\n')
    L.append('| 图片 | 尺寸 | 基线框 | 检出 | 匹配 | 多余 | 召回 | 平均 IoU | 分数差 | P50(ms) |')
    L.append('|---|---|---|---|---|---|---|---|---|---|')
    for r in dets:
        L.append('| %s | %d | %d | %d | %d | %d | %.2f | %.3f | %+.3f | %.2f |' % (
            r['image'], r['size'], r['gt'], r['det'], r['matched'], r['extra'],
            r['recall'] or 0, r['mean_iou'] or 0, r['dscore'] or 0, r['p50']))
    L.append('')

    # 4 量化精度
    L.append('## 4 量化精度代价\n')
    L.append('### 4.1 EdgeFace：与原模型的余弦相似度（11 张对齐人脸）\n')
    L.append('| 变体 | 体积 | cos 最小 | cos 均值 | cos P5 | 相似度矩阵最大偏差 |')
    L.append('|---|---|---|---|---|---|')
    for r in acc.get('edgeface', []):
        if 'error' in r:
            L.append('| %s | — | — | — | — | 失败：%s |' % (r['variant'], r['error'][:40]))
            continue
        L.append('| %s | %.1f KB | %.3f | %.3f | %.3f | %.3f |' % (
            r['variant'], r['size_kb'], r['cos_min'], r['cos_mean'], r['cos_p5'], r['pair_max_abs_diff']))
    L.append('')
    L.append('### 4.2 MiniFASNetV2：真人分数偏移（3 张样本）\n')
    L.append('| 变体 | 体积 | 平均偏移 | 最大偏移 | 判定一致 |')
    L.append('|---|---|---|---|---|')
    for r in acc.get('minifas', []):
        if 'error' in r:
            continue
        L.append('| %s | %.1f KB | %.4f | %.4f | %d/%d |' % (
            r['variant'], r['size_kb'], r['dev_mean'], r['dev_max'], r['agree'], r['n']))
    L.append('')
    L.append('### 4.3 SCRFD：检测结果与 FP32 的一致性（5 张图，640 输入）\n')
    L.append('| 变体 | 体积 | 召回 | 多余框 | 平均 IoU | 分数差 |')
    L.append('|---|---|---|---|---|---|')
    for r in detq:
        if 'error' in r:
            continue
        L.append('| %s | %.1f KB | %.3f | %d | %.3f | %+.3f |' % (
            r['variant'], r['size_kb'], r['recall'], r['extra'], r['mean_iou'], r['dscore']))
    L.append('')

    # 5 端到端
    L.append('## 5 端到端单帧成本（17 人合影，每帧取前 5 张脸做识别与活体）\n')
    L.append('| 配置 | 检测输入 | 每帧耗时 |')
    L.append('|---|---|---|')
    for r in frame:
        if 'error' in r:
            continue
        L.append('| %s | %d | %.1f ms |' % (r['config'], r['size'], r['frame_p50_ms']))
    L.append('')

    # 6 结论
    L.append('## 6 结论\n')
    L.append('1. **体积**：三个模型 INT8 后合计 9.0 MB → 3.0 MB（约 3.0×），其中检测 2.4 MB→0.76 MB、'
             '识别 5.0 MB→1.6 MB、活体 1.7 MB→0.63 MB，APK 可少放约 6 MB。')
    L.append('2. **桌面 CPU 上 INT8 不加速**：检测 INT8 24.3 ms 反而比 FP32 18.7 ms 慢 30%，'
             '活体 2.2 ms vs 1.9 ms，识别 2.2 ms vs 2.5 ms 基本持平。原因是 x86 的 QDQ 路径要插入'
             '量化/反量化与布局转换，本机 MLAS 没有走 VNNI 快路径。')
    L.append('3. **量化精度**：检测各变体召回 1.00、平均 IoU 0.96+；活体分数偏移 <0.002；'
             '识别只有 per-channel + Conv/MatMul/Gemm 这一档能保住 cos 均值 0.91，全算子量化会掉到 0.06。')
    L.append('4. **输入尺寸是最大的油门**：检测推理 640→480 由 6.46 ms 降到 3.82 ms（0.59×），'
             '合影召回 17→16；→320 降到 1.69 ms（0.26×），但合影只剩 8 张，不可用。'
             '建议 640 为主、480 作为低端机档位。')
    L.append('5. **动态量化对识别更准但更慢**：EdgeFace 动态量化 cos 0.954（比静态 0.910 好），'
             '但延迟 5.9 ms vs 2.2 ms，不适合实时链路，可作为精度对照基线。')
    L.append('6. **模型侧已到边际收益递减**：onnxsim 简化后检测 24.9→24.8 ms、识别 2.27→2.13 ms、'
             '活体无变化，说明图里没有冗余节点可删。')
    L.append('')
    L.append('## 7 下一步建议\n')
    L.append('1. 真机（ARM64）复测 INT8：ORT 在 ARM 上走 QLinearConv + NEON dot，常见 1.5–2.5× 加速，'
             '这与 x86 的结论相反，必须用手机数据定案。')
    L.append('2. 应用侧做“每 N 帧识别一次 + 跟踪复用特征”，把 17 人场景的每帧成本从 40 ms 压到 12 ms 量级。')
    L.append('3. 若坚持 INT8，建议保留 FP32 兜底并在启动时做 3 次预热计时，按实测选择更快的一份权重。')

    p = os.path.join(OUT, 'report.md')
    with open(p, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    print('wrote', p, len(L), 'lines')


if __name__ == '__main__':
    main()