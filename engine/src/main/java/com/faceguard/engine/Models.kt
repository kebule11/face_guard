package com.faceguard.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import java.nio.FloatBuffer

/** 五点对齐：求把检测关键点映射到 ArcFace 112×112 模板的相似变换 [a,b,tx,ty]。 */
class Aligner {
    private val template = floatArrayOf(
        38.2946f, 51.6963f,
        73.5318f, 51.5014f,
        56.0252f, 71.7366f,
        41.5493f, 92.3655f,
        70.7299f, 92.2041f
    )

    fun solve(kps: FloatArray): FloatArray {
        var xm = 0f; var ym = 0f; var um = 0f; var vm = 0f
        for (i in 0 until 5) {
            xm += kps[i * 2]; ym += kps[i * 2 + 1]
            um += template[i * 2]; vm += template[i * 2 + 1]
        }
        xm /= 5f; ym /= 5f; um /= 5f; vm /= 5f

        var sdx2 = 0f; var sa = 0f; var sb = 0f
        for (i in 0 until 5) {
            val dx = kps[i * 2] - xm
            val dy = kps[i * 2 + 1] - ym
            val du = template[i * 2] - um
            val dv = template[i * 2 + 1] - vm
            sdx2 += dx * dx + dy * dy
            sa += dx * du + dy * dv
            sb += dx * dv - dy * du
        }
        if (sdx2 < 1e-6f) return floatArrayOf(1f, 0f, 0f, 0f)
        val a = sa / sdx2
        val b = sb / sdx2
        val tx = um - a * xm + b * ym
        val ty = vm - b * xm - a * ym
        return floatArrayOf(a, b, tx, ty)
    }
}

/** SCRFD-500M-KPS 检测器。兼容 [N,C] 二维与 [1,N,C] 三维输出。 */
class Detector(
    private val env: OrtEnvironment,
    modelBytes: ByteArray,
    private val inputSize: Int = 640,
    private val scoreThreshold: Float = 0.5f,
    private val nmsThreshold: Float = 0.4f
) : AutoCloseable {

    private val session: OrtSession = env.createSession(modelBytes, tunedOptions())
    private val inputName: String = session.inputNames.first()
    private val aligner = Aligner()

    @Volatile var lastTiming: String = ""

    class Raw(val box: FloatArray, val kps: FloatArray, val score: Float)

    fun detect(argb: IntArray, width: Int, height: Int): List<Raw> {
        val t0 = System.nanoTime()
        val (blob, scale) = ImageOps.letterboxBlob(argb, width, height, inputSize)
        val shape = longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
        val tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(blob), shape)
        val flats = ArrayList<FloatArray>()
        val classes = ArrayList<Int>()
        tensor.use { input ->
            session.run(mapOf(inputName to input)).use { result ->
                for (entry in result) {
                    val t = entry.value as OnnxTensor
                    val buf = t.floatBuffer
                    val arr = FloatArray(buf.remaining())
                    buf.get(arr)
                    flats.add(arr)
                    classes.add(t.info.shape.last().toInt())
                }
            }
        }
        val tRun = System.nanoTime()

        // 按最后一维把 9 个输出分成 score(1)/bbox(4)/kps(10) 三组，键是候选数 N
        val scores = HashMap<Int, FloatArray>()
        val boxes = HashMap<Int, FloatArray>()
        val kpsMap = HashMap<Int, FloatArray>()
        for (i in flats.indices) {
            val flat = flats[i]
            val c = classes[i]
            if (c != 1 && c != 4 && c != 10) continue
            // 键是候选数 N（= 元素个数 / 每个候选的通道数），不能直接用 flat.size
            val n = flat.size / c
            when (c) {
                1 -> scores[n] = flat
                4 -> boxes[n] = flat
                10 -> kpsMap[n] = flat
            }
        }
        val out = ArrayList<Raw>()
        for ((n, scoreArr) in scores) {
            val bboxArr = boxes[n] ?: continue
            val kpsArr = kpsMap[n]
            val fm = Math.sqrt(n / 2.0).toInt().coerceAtLeast(1)
            val stride = inputSize.toFloat() / fm
            for (i in 0 until n) {
                val sc = scoreArr[i]
                if (sc < scoreThreshold) continue
                val cell = i / 2
                val cx = (cell % fm) * stride
                val cy = (cell / fm) * stride
                val box = floatArrayOf(
                    (cx - bboxArr[i * 4] * stride) / scale,
                    (cy - bboxArr[i * 4 + 1] * stride) / scale,
                    (cx + bboxArr[i * 4 + 2] * stride) / scale,
                    (cy + bboxArr[i * 4 + 3] * stride) / scale
                )
                val kps = FloatArray(10)
                if (kpsArr != null) {
                    for (k in 0 until 5) {
                        kps[k * 2] = (cx + kpsArr[i * 10 + k * 2] * stride) / scale
                        kps[k * 2 + 1] = (cy + kpsArr[i * 10 + k * 2 + 1] * stride) / scale
                    }
                }
                clamp(box, 0f, width.toFloat(), 0f, height.toFloat())
                out.add(Raw(box, kps, sc))
            }
        }
        val kept = nms(out)
        val t1 = System.nanoTime()
        lastTiming = "blob=${(tRun - t0) / 1_000_000}ms run=${(t1 - tRun) / 1_000_000}ms cand=${out.size} keep=${kept.size}"
        return kept
    }

    fun alignedBlob(argb: IntArray, width: Int, height: Int, kps: FloatArray): FloatArray {
        val transform = aligner.solve(kps)
        return ImageOps.warpAligned(argb, width, height, transform)
    }

    private fun clamp(b: FloatArray, minX: Float, maxX: Float, minY: Float, maxY: Float) {
        b[0] = b[0].coerceIn(minX, maxX); b[2] = b[2].coerceIn(minX, maxX)
        b[1] = b[1].coerceIn(minY, maxY); b[3] = b[3].coerceIn(minY, maxY)
    }

    private fun nms(items: List<Raw>): List<Raw> {
        val sorted = items.sortedByDescending { it.score }
        val keep = ArrayList<Raw>()
        val suppressed = BooleanArray(sorted.size)
        for (i in sorted.indices) {
            if (suppressed[i]) continue
            keep.add(sorted[i])
            for (j in i + 1 until sorted.size) {
                if (!suppressed[j] && ImageOps.iou(sorted[i].box, sorted[j].box) > nmsThreshold) {
                    suppressed[j] = true
                }
            }
        }
        return keep
    }

    override fun close() = session.close()

    companion object {
        fun tunedOptions(): OrtSession.SessionOptions =
            OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(1)
                setInterOpNumThreads(1)
            }
    }
}

/** EdgeFace-XXS 识别器：112×112 → 512 维归一化特征。 */
class Recognizer(private val env: OrtEnvironment, modelBytes: ByteArray) : AutoCloseable {
    private val session = env.createSession(modelBytes, Detector.tunedOptions())
    private val inputName = session.inputNames.first()

    fun embed(blob: FloatArray): FloatArray {
        val tensor = OnnxTensor.createTensor(
            env, FloatBuffer.wrap(blob), longArrayOf(1, 3, 112, 112)
        )
        tensor.use { input ->
            session.run(mapOf(inputName to input)).use { r ->
                val t = r.get(0) as OnnxTensor
                val buf = t.floatBuffer
                val arr = FloatArray(buf.remaining())
                buf.get(arr)
                return ImageOps.l2norm(arr)
            }
        }
    }

    override fun close() = session.close()
}

/** MiniFASNetV2 活体：80×80 BGR 0..255 → 真人分数。 */
class Liveness(private val env: OrtEnvironment, modelBytes: ByteArray) : AutoCloseable {
    private val session = env.createSession(modelBytes, Detector.tunedOptions())
    private val inputName = session.inputNames.first()

    fun realScore(blob: FloatArray): Float {
        val tensor = OnnxTensor.createTensor(
            env, FloatBuffer.wrap(blob), longArrayOf(1, 3, 80, 80)
        )
        tensor.use { input ->
            session.run(mapOf(inputName to input)).use { r ->
                val t = r.get(0) as OnnxTensor
                val buf = t.floatBuffer
                val arr = FloatArray(buf.remaining())
                buf.get(arr)
                val probs = ImageOps.softmax(arr)
                return if (probs.size > 1) probs[1] else probs[0]
            }
        }
    }

    override fun close() = session.close()
}

/** 三模型打包，按 fp32/int8 各缓存一份。 */
class Models(val det: Detector, val rec: Recognizer, val live: Liveness, val int8: Boolean) : AutoCloseable {
    override fun close() {
        det.close(); rec.close(); live.close()
    }

    companion object {
        fun load(context: Context, int8: Boolean): Models {
            val env = OrtEnvironment.getEnvironment()
            val suffix = if (int8) "int8" else "fp32"
            return Models(
                Detector(env, readAsset(context, "models/scrfd_500m_kps_$suffix.onnx")),
                Recognizer(env, readAsset(context, "models/edgeface_xxs_$suffix.onnx")),
                Liveness(env, readAsset(context, "models/minifasnetv2_$suffix.onnx")),
                int8
            )
        }

        fun readAsset(context: Context, path: String): ByteArray =
            context.assets.open(path).use { it.readBytes() }
    }
}