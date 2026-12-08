package com.faceguard.engine

import android.app.Service
import android.content.Intent
import android.os.IBinder
import android.util.Log
import ai.onnxruntime.OrtEnvironment
import com.faceguard.ipc.FaceResult
import com.faceguard.ipc.IFaceCallback
import com.faceguard.ipc.IFaceEngine

/** OrtEnvironment 是进程级单例，放在独立进程里只初始化一次。 */
object OrtHolder {
    val env: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }
}

/**
 * 独立进程里的推理服务：只做 IPC 转发，真正的调度在 EngineCore。
 * 跑在 android:process=":engine" 里，与 UI 进程隔离。
 */
class EngineService : Service() {

    private lateinit var core: EngineCore

    override fun onCreate() {
        super.onCreate()
        core = EngineCore(this)
        core.configure(2, 8, true)
        Thread { core.warmUp() }.start()
        Log.i(EngineCore.TAG, "engine service onCreate pid=${android.os.Process.myPid()}")
    }

    override fun onBind(intent: Intent?): IBinder = binder

    override fun onDestroy() {
        core.shutdown()
        super.onDestroy()
    }

    private val binder = object : IFaceEngine.Stub() {
        override fun analyze(
            y: ByteArray?, uv: ByteArray?,
            width: Int, height: Int,
            rowStrideY: Int, rowStrideUv: Int, vOffset: Int,
            rotation: Int, seq: Int, captureMs: Long,
            cb: IFaceCallback?
        ) {
            if (y == null || uv == null || cb == null) return
            core.enqueue(
                y, uv, width, height, rowStrideY, rowStrideUv, vOffset,
                rotation, seq, captureMs
            ) { r: FaceResult ->
                try {
                    cb.onResult(r)
                } catch (t: Throwable) {
                    Log.w(EngineCore.TAG, "回调失败", t)
                }
            }
        }

        override fun configure(threads: Int, queueCapacity: Int, int8: Boolean) =
            core.configure(threads, queueCapacity, int8)

        override fun statsJson(): String = core.statsJson()

        override fun resetStats() = core.resetStats()

        override fun enginePid(): Int = core.enginePid()

        override fun crashForTest() {
            Log.w(EngineCore.TAG, "crashForTest: 主动终止推理进程 pid=${android.os.Process.myPid()}")
            android.os.Process.killProcess(android.os.Process.myPid())
        }
    }
}