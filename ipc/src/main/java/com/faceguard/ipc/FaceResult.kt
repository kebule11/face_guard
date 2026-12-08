package com.faceguard.ipc

import android.os.Parcelable
import kotlinx.parcelize.Parcelize

/**
 * 一帧的处理结果。
 *
 * 时间戳都是 SystemClock.elapsedRealtimeNanos() 换算出的毫秒：
 * captureMs 相机出帧、enqueueMs 交给引擎、startMs 开始推理、endMs 推理结束。
 * detMs 为负表示这一帧被信号量拒绝（丢帧），此时 faces 为空。
 */
@Parcelize
data class FaceResult(
    var seq: Int = 0,
    var captureMs: Long = 0,
    var enqueueMs: Long = 0,
    var startMs: Long = 0,
    var endMs: Long = 0,
    var detMs: Float = 0f,
    var postMs: Float = 0f,
    var totalMs: Float = 0f,
    var frameWidth: Int = 0,
    var frameHeight: Int = 0,
    var rotation: Int = 0,
    var queueDepth: Int = 0,
    var workerId: Int = 0,
    /** 0=正常；1=被信号量拒绝（丢帧）；2=IPC/服务异常。 */
    var err: Int = ERR_OK,
    var faces: List<FaceBox> = emptyList()
) : Parcelable {
    companion object {
        const val ERR_OK = 0
        const val ERR_DROPPED = 1
        const val ERR_IPC = 2
    }
}