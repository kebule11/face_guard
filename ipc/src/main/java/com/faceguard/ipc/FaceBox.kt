package com.faceguard.ipc

import android.os.Parcelable
import kotlinx.parcelize.Parcelize

/** 单张脸的检测与识别结果，坐标是原图（未做镜像）像素。 */
@Parcelize
data class FaceBox(
    var left: Float,
    var top: Float,
    var right: Float,
    var bottom: Float,
    var detScore: Float,
    var realScore: Float,
    var livenessMs: Float,
    var recognizeMs: Float,
    /** EdgeFace 的 512 维特征，用于注册与比对。 */
    var embedding: FloatArray = FloatArray(0)
) : Parcelable