package com.faceguard.engine

import android.content.Context
import android.os.Process
import android.os.SystemClock
import android.os.Trace
import android.util.Log
import com.faceguard.ipc.FaceBox
import com.faceguard.ipc.FaceResult
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.FutureTask
import java.util.concurrent.Semaphore
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.max
import kotlin.math.min

/**
 * 推理引擎核心：信号量准入 + 有界队列 + 固定线程池。
 *
 * analyze() 不阻塞调用方，结果通过 callback 回送；被信号量拒绝的帧立即返回 detMs = -1。
 */
class EngineCore(private val context: Context) {

    @Volatile private var threads = 2
    @Volatile private var capacity = 8
    @Volatile private var useInt8 = true

    private var pool: ExecutorService = newPool(threads)
    private var sem: Semaphore? = Semaphore(capacity)

    /** 线程命名固定为 fg-infer-N，workerId() 依赖这个格式，Perfetto 里也靠它区分线程。 */
    private fun newPool(n: Int): ExecutorService {
        val idx = AtomicInteger(1)
        return Executors.newFixedThreadPool(n) { r ->
            Thread(r, "fg-infer-${idx.getAndIncrement()}").apply { isDaemon = true }
        }
    }

    @Volatile private var models: Models? = null
    private val queue = ConcurrentLinkedQueue<FutureTask<*>>()
    private val queueDepth = AtomicInteger(0)

    private val analyzed = AtomicInteger(0)
    private val dropped = AtomicInteger(0)
    /** 已拿到许可、正在排队或执行的任务数（信号量占用量）。 */
    private val inflight = AtomicInteger(0)
    private val latencies = IntArray(2048)
    private var latCount = 0
    private val lock = Any()

    fun warmUp() {
        try {
            val m = models()
            val t0 = System.nanoTime()
            val dummy = IntArray(640 * 480) { 0xFF808080.toInt() }
            m.det.detect(dummy, 640, 480)
            m.live.realScore(FloatArray(3 * 80 * 80))
            Log.i(TAG, "warmUp ${(System.nanoTime() - t0) / 1_000_000}ms int8=$useInt8")
        } catch (t: Throwable) {
            Log.e(TAG, "warmUp 失败", t)
        }
    }

    private fun suffix() = if (useInt8) "int8" else "fp32"

    /** 惰性加载；INT8 失败自动回退 FP32，避免整组实验数据为空。 */
    private fun models(): Models {
        models?.let { return it }
        synchronized(this) {
            models?.let { return it }
            val loaded = try {
                Models.load(context, useInt8)
            } catch (t: Throwable) {
                Log.e(TAG, "int8 模型加载失败，回退 FP32", t)
                useInt8 = false
                Models.load(context, false)
            }
            models = loaded
            return loaded
        }
    }

    fun configure(newThreads: Int, newCapacity: Int, int8: Boolean) {
        synchronized(this) {
            val needPool = newThreads != threads
            val needModels = int8 != useInt8
            threads = newThreads.coerceIn(1, 8)
            capacity = max(0, newCapacity)
            if (needPool) {
                pool.shutdown()
                pool = newPool(threads)
            }
            sem = if (capacity > 0) Semaphore(capacity) else null
            if (needModels) {
                useInt8 = int8
                models?.close()
                models = null
                models()
            }
        }
        Log.i(TAG, "configure threads=$threads capacity=$capacity int8=$useInt8")
    }

    /** 非阻塞提交一帧。 */
    fun enqueue(
        y: ByteArray, uv: ByteArray,
        width: Int, height: Int,
        rowStrideY: Int, rowStrideUv: Int, vOffset: Int,
        rotation: Int, seq: Int, captureMs: Long,
        callback: (FaceResult) -> Unit
    ) {
        val enqueueMs = SystemClock.elapsedRealtime()
        val sema = sem
        if (sema != null && !sema.tryAcquire()) {
            dropped.incrementAndGet()
            callback(
                FaceResult(
                    seq = seq, captureMs = captureMs, enqueueMs = enqueueMs,
                    startMs = enqueueMs, endMs = enqueueMs,
                    detMs = -1f, postMs = 0f, totalMs = 0f,
                    frameWidth = width, frameHeight = height, rotation = rotation,
                    queueDepth = queueDepth.get(), workerId = -1,
                    err = FaceResult.ERR_DROPPED
                )
            )
            return
        }
        val depth = queueDepth.incrementAndGet()
        inflight.incrementAndGet()
        val task = FutureTask {
            try {
                Trace.beginSection("fg_frame")
                runFrame(
                    y, uv, width, height, rowStrideY, rowStrideUv, vOffset,
                    rotation, seq, captureMs, enqueueMs, depth, callback
                )
            } finally {
                Trace.endSection()
                queueDepth.decrementAndGet()
                inflight.decrementAndGet()
                sema?.release()
            }
        }
        queue.add(task)
        try {
            pool.execute(task)
        } catch (t: Throwable) {
            queue.remove(task)
            queueDepth.decrementAndGet()
            inflight.decrementAndGet()
            sema?.release()
            Log.e(TAG, "提交失败", t)
        }
    }

    private fun runFrame(
        y: ByteArray, uv: ByteArray,
        width: Int, height: Int,
        rowStrideY: Int, rowStrideUv: Int, vOffset: Int,
        rotation: Int, seq: Int, captureMs: Long,
        enqueueMs: Long, depth: Int,
        callback: (FaceResult) -> Unit
    ) {
        val startMs = SystemClock.elapsedRealtime()
        val m = models()
        Trace.beginSection("fg_pre")
        var argb = ImageOps.yuvToArgb(y, uv, width, height, rowStrideY, rowStrideUv, vOffset)
        var w = width
        var h = height
        if (rotation != 0) {
            val (r, rw, rh) = ImageOps.rotate(argb, w, h, rotation)
            argb = r; w = rw; h = rh
        }
        Trace.endSection()
        val detT0 = System.nanoTime()
        Trace.beginSection("fg_det")
        val raws = m.det.detect(argb, w, h)
        Trace.endSection()
        val detMs = (System.nanoTime() - detT0) / 1_000_000f

        val faces = ArrayList<FaceBox>(raws.size)
        var postMs = 0f
        Trace.beginSection("fg_post")
        for (raw in raws) {
            val recT0 = System.nanoTime()
            val aligned = m.det.alignedBlob(argb, w, h, raw.kps)
            val emb = m.rec.embed(aligned)
            val recMs = (System.nanoTime() - recT0) / 1_000_000f
            val liveT0 = System.nanoTime()
            val liveBlob = ImageOps.livenessBlob(argb, w, h, raw.box)
            val real = m.live.realScore(liveBlob)
            val liveMs = (System.nanoTime() - liveT0) / 1_000_000f
            postMs += recMs + liveMs
            emb.size
            faces.add(
                FaceBox(
                    left = raw.box[0], top = raw.box[1],
                    right = raw.box[2], bottom = raw.box[3],
                    detScore = raw.score, realScore = real,
                    livenessMs = liveMs, recognizeMs = recMs,
                    embedding = emb
                )
            )
        }
        Trace.endSection()
        val endMs = SystemClock.elapsedRealtime()
        analyzed.incrementAndGet()
        record((endMs - startMs).toInt())
        callback(
            FaceResult(
                seq = seq, captureMs = captureMs, enqueueMs = enqueueMs,
                startMs = startMs, endMs = endMs,
                detMs = detMs, postMs = postMs, totalMs = (endMs - startMs).toFloat(),
                frameWidth = w, frameHeight = h, rotation = rotation,
                queueDepth = depth, workerId = workerId(), faces = faces
            )
        )
    }

    private fun workerId(): Int = (Thread.currentThread().name.substringAfterLast('-').toIntOrNull() ?: 0)

    /**
     * 自检用：对整张 ARGB 图跑检测 + 对齐 + 识别，返回面积最大那张脸的 512 维特征。
     * 不经过相机与队列，用于核对“对齐是否正确”，避免不同人得到相近特征。
     */
    fun embedFirst(argb: IntArray, w: Int, h: Int): FloatArray? {
        val m = models()
        val raws = m.det.detect(argb, w, h)
        if (raws.isEmpty()) return null
        val best = raws.maxByOrNull {
            (it.box[2] - it.box[0]).coerceAtLeast(0f) * (it.box[3] - it.box[1]).coerceAtLeast(0f)
        } ?: return null
        val aligned = m.det.alignedBlob(argb, w, h, best.kps)
        return m.rec.embed(aligned)
    }

    private fun record(ms: Int) {
        synchronized(lock) {
            if (latCount < latencies.size) latencies[latCount++] = ms
        }
    }

    fun resetStats() {
        analyzed.set(0); dropped.set(0)
        synchronized(lock) { latCount = 0 }
        Log.i(TAG, "resetStats")
    }

    fun statsJson(): String {
        val arr: IntArray
        synchronized(lock) { arr = latencies.copyOf(latCount) }
        arr.sort()
        fun pct(p: Double): Int = if (arr.isEmpty()) 0 else arr[min(arr.size - 1, (arr.size * p).toInt())]
        return """{"analyzed":${analyzed.get()},"dropped":${dropped.get()},"queue":${queueDepth.get()},""" +
            """"permits":${sem?.availablePermits() ?: -1},"inflight":${inflight.get()},""" +
            """"p50":${pct(0.50)},"p95":${pct(0.95)},"max":${arr.lastOrNull() ?: 0},""" +
            """"threads":$threads,"capacity":$capacity,"int8":$useInt8,"pid":${Process.myPid()},""" +
            """"cpuMs":${Process.getElapsedCpuTime()},"timing":"${models?.det?.lastTiming ?: ""}"}"""
    }

    fun enginePid(): Int = Process.myPid()

    fun shutdown() {
        pool.shutdownNow()
        models?.close()
        models = null
    }

    companion object {
        const val TAG = "FaceGuard"
    }
}