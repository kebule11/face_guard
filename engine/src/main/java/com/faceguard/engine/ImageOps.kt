package com.faceguard.engine

import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/** 像素级工具：YUV 转换、旋转、letterbox、对齐裁剪。全部用 ARGB_8888 的 Int 数组表示图像。 */
object ImageOps {

    /**
     * YUV_420_888 → ARGB（BT.601 全范围近似，与 OpenCV cvtColor 结果接近）。
     *
     * uv 采用平面打包：前 uSize 字节是 U 平面，后 vSize 字节是 V 平面，
     * rowStrideUv 是 U/V 平面每行的字节数，vOffset 是 V 平面相对 uv 起点的偏移。
     */
    fun yuvToArgb(
        y: ByteArray, uv: ByteArray, width: Int, height: Int,
        rowStrideY: Int, rowStrideUv: Int, vOffset: Int
    ): IntArray {
        val out = IntArray(width * height)
        for (row in 0 until height) {
            val yBase = row * rowStrideY
            val uvBase = (row / 2) * rowStrideUv
            for (col in 0 until width) {
                val yv = (y[yBase + col].toInt() and 0xFF)
                val uvIndex = uvBase + (col / 2)
                val u = (uv[uvIndex].toInt() and 0xFF) - 128
                val v = (uv[uvIndex + vOffset].toInt() and 0xFF) - 128
                val r = (yv + 1.402f * v)
                val g = (yv - 0.344136f * u - 0.714136f * v)
                val b = (yv + 1.772f * u)
                out[row * width + col] =
                    (0xFF shl 24) or (clamp(r) shl 16) or (clamp(g) shl 8) or clamp(b)
            }
        }
        return out
    }

    private fun clamp(v: Float): Int = when {
        v <= 0f -> 0
        v >= 255f -> 255
        else -> v.toInt()
    }

    /** 顺时针旋转 0/90/180/270 度，返回新图与新宽高。 */
    fun rotate(src: IntArray, w: Int, h: Int, degrees: Int): Triple<IntArray, Int, Int> {
        return when (((degrees % 360) + 360) % 360) {
            90 -> {
                val dst = IntArray(w * h)
                for (y in 0 until h) for (x in 0 until w) {
                    dst[x * h + (h - 1 - y)] = src[y * w + x]
                }
                Triple(dst, h, w)
            }
            180 -> {
                val dst = IntArray(w * h)
                for (i in 0 until w * h) dst[i] = src[w * h - 1 - i]
                Triple(dst, w, h)
            }
            270 -> {
                val dst = IntArray(w * h)
                for (y in 0 until h) for (x in 0 until w) {
                    dst[(w - 1 - x) * h + y] = src[y * w + x]
                }
                Triple(dst, h, w)
            }
            else -> Triple(src, w, h)
        }
    }

    /** 双线性采样，坐标为原图像素坐标。 */
    private fun sample(src: IntArray, w: Int, h: Int, fx: Float, fy: Float): IntArray {
        val x = fx.coerceIn(0f, (w - 1).toFloat())
        val y = fy.coerceIn(0f, (h - 1).toFloat())
        val x0 = floor(x).toInt().coerceIn(0, w - 1)
        val y0 = floor(y).toInt().coerceIn(0, h - 1)
        val x1 = min(x0 + 1, w - 1)
        val y1 = min(y0 + 1, h - 1)
        val dx = x - x0
        val dy = y - y0
        val p00 = src[y0 * w + x0]; val p10 = src[y0 * w + x1]
        val p01 = src[y1 * w + x0]; val p11 = src[y1 * w + x1]
        val rgb = IntArray(3)
        for (c in 0 until 3) {
            val sh = 16 - c * 8
            val a = ((p00 shr sh) and 0xFF) * (1 - dx) + ((p10 shr sh) and 0xFF) * dx
            val b = ((p01 shr sh) and 0xFF) * (1 - dx) + ((p11 shr sh) and 0xFF) * dx
            rgb[c] = (a * (1 - dy) + b * dy).toInt()
        }
        return rgb
    }

    /**
     * letterbox 到 size×size，贴在左上角，返回 CHW、RGB、((v-127.5)/128) 的 FloatArray。
     * 返回值第二项是缩放系数（原图 → 输入）。
     */
    /**
     * 等比缩放后贴左上、其余补 0（即均值灰），RGB 通道、(v-127.5)/128。
     * 用最近邻取样并直接写进 FloatArray，避免逐像素建 IntArray 造成的 200ms 级开销。
     */
    fun letterboxBlob(src: IntArray, w: Int, h: Int, size: Int): Pair<FloatArray, Float> {
        val scale = min(size.toFloat() / w, size.toFloat() / h)
        val nw = (w * scale).toInt().coerceAtLeast(1)
        val nh = (h * scale).toInt().coerceAtLeast(1)
        val plane = size * size
        val blob = FloatArray(3 * plane)
        val inv = 1f / scale
        for (y in 0 until nh) {
            val sy = ((y + 0.5f) * inv).toInt().coerceIn(0, h - 1)
            val rowBase = sy * w
            val dstRow = y * size
            val bBase = plane
            val gBase = 2 * plane
            for (x in 0 until nw) {
                val sx = ((x + 0.5f) * inv).toInt().coerceIn(0, w - 1)
                val px = src[rowBase + sx]
                val i = dstRow + x
                blob[i] = (((px shr 16) and 0xFF) - 127.5f) * 0.0078125f
                blob[bBase + i] = (((px shr 8) and 0xFF) - 127.5f) * 0.0078125f
                blob[gBase + i] = ((px and 0xFF) - 127.5f) * 0.0078125f
            }
        }
        return blob to scale
    }

    /**
     * 按五点相似变换把脸对齐到 112×112（ArcFace 模板），返回 CHW、RGB、((v-127.5)/127.5)。
     * 这里直接用求得的变换参数做逆映射，避免引入 OpenCV 依赖。
     */
    fun warpAligned(
        src: IntArray, w: Int, h: Int, transform: FloatArray, out: Int = 112
    ): FloatArray {
        val plane = out * out
        val blob = FloatArray(3 * plane)
        // transform = [a, b, tx, ty] 表示 x' = a*x - b*y + tx, y' = b*x + a*y + ty（正向）
        val a = transform[0]; val b = transform[1]
        val tx = transform[2]; val ty = transform[3]
        val det = a * a + b * b
        if (det < 1e-8f) return blob
        for (y in 0 until out) for (x in 0 until out) {
            // 精确逆变换：transform 把原图坐标映射到模板坐标（dst = A*src + t），
            // 因此这里要用 A 的逆把模板坐标 (x,y) 还原成原图坐标。
            val dx = x - tx
            val dy = y - ty
            val sx = (a * dx + b * dy) / det
            val sy = (-b * dx + a * dy) / det
            val px = sample(src, w, h, sx, sy)
            val i = y * out + x
            blob[i] = (px[0] - 127.5f) / 127.5f
            blob[plane + i] = (px[1] - 127.5f) / 127.5f
            blob[2 * plane + i] = (px[2] - 127.5f) / 127.5f
        }
        return blob
    }

    // 模板均值与中心（与 ArcFace 112 模板一致）
    private const val OUT_CENTER = 55.5f
    private const val TX_CENTER = 56.0f
    private const val TY_CENTER = 71.7f

    /** 活体输入：以 bbox 中心扩 2.7 倍裁剪，缩放到 80×80，BGR、0..255 不归一化。 */
    fun livenessBlob(src: IntArray, w: Int, h: Int, box: FloatArray, out: Int = 80): FloatArray {
        val cx = (box[0] + box[2]) / 2f
        val cy = (box[1] + box[3]) / 2f
        val bw = (box[2] - box[0]) * 2.7f
        val bh = (box[3] - box[1]) * 2.7f
        val plane = out * out
        val blob = FloatArray(3 * plane)
        for (y in 0 until out) for (x in 0 until out) {
            val sx = cx - bw / 2f + (x + 0.5f) * bw / out
            val sy = cy - bh / 2f + (y + 0.5f) * bh / out
            val px = sample(src, w, h, sx, sy)
            val i = y * out + x
            blob[i] = px[2].toFloat()   // B
            blob[plane + i] = px[1].toFloat()
            blob[2 * plane + i] = px[0].toFloat()
        }
        return blob
    }

    fun l2norm(v: FloatArray): FloatArray {
        var s = 0f
        for (x in v) s += x * x
        val n = Math.sqrt(s.toDouble()).toFloat().coerceAtLeast(1e-6f)
        return FloatArray(v.size) { v[it] / n }
    }

    fun softmax(v: FloatArray): FloatArray {
        var m = Float.NEGATIVE_INFINITY
        for (x in v) if (x > m) m = x
        var s = 0.0
        val e = FloatArray(v.size) { Math.exp((v[it] - m).toDouble()).toFloat().also { s += it } }
        return FloatArray(v.size) { (e[it] / s).toFloat() }
    }

    fun iou(a: FloatArray, b: FloatArray): Float {
        val x1 = max(a[0], b[0]); val y1 = max(a[1], b[1])
        val x2 = min(a[2], b[2]); val y2 = min(a[3], b[3])
        val inter = max(0f, x2 - x1) * max(0f, y2 - y1)
        val areaA = max(0f, a[2] - a[0]) * max(0f, a[3] - a[1])
        val areaB = max(0f, b[2] - b[0]) * max(0f, b[3] - b[1])
        val union = areaA + areaB - inter
        return if (union <= 1e-6f) 0f else inter / union
    }
}