// IFaceCallback.aidl
package com.faceguard.ipc;

import com.faceguard.ipc.FaceResult;

oneway interface IFaceCallback {
    void onResult(in FaceResult result);
}