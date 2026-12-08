// IFaceEngine.aidl
package com.faceguard.ipc;

import com.faceguard.ipc.IFaceCallback;
import com.faceguard.ipc.FaceResult;

interface IFaceEngine {
    // 异步提交一帧：立即返回，结果通过 callback 回送（被丢弃时 detMs = -1）
    oneway void analyze(in byte[] y, in byte[] uv,
                        int width, int height,
                        int rowStrideY, int rowStrideUv, int vOffset,
                        int rotation, int seq, long captureMs,
                        in IFaceCallback cb);

    // threads: 1/2/4；queueCapacity: 2/8/0(无界)；int8: 是否用 INT8 模型
    void configure(int threads, int queueCapacity, boolean int8);

    String statsJson();

    void resetStats();

    int enginePid();

    // 故障注入：让推理进程自杀，用于验证客户端的断连提示与重连（实验要求「模拟推理服务意外终止」）
    void crashForTest();
}