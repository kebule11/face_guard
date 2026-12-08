"""跑 C1–C6 十组对照：逐组启动 App、等待结束、拉回 CSV。

参数全部通过 am start 的 extras 传入，App 侧 parseIntent 读取后自动跑、到秒 finish。
"""
import os, subprocess, sys, time, glob

ADB = r"D:/dev/android-sdk/platform-tools/adb.exe"
DEV = "192.168.2.21:37375"
PKG = "com.faceguard.app"
REMOTE_DIR = "/sdcard/Android/data/com.faceguard.app/files/csv"
LOCAL_DIR = r"D:/dev/faceguard/csv"
SECS = 25

# tag, mode, threads, queue, int8, capture
CONFIGS = [
    ("c1_base",   "dual",   2, 8, False, "pipeline"),
    ("c2_int8",   "dual",   2, 8, True,  "pipeline"),
    ("c3_single", "single", 2, 8, False, "pipeline"),
    ("c4_thr1",   "dual",   1, 8, False, "pipeline"),
    ("c4_thr4",   "dual",   4, 8, False, "pipeline"),
    ("c5_cap2",   "dual",   2, 2, False, "pipeline"),
    ("c5_capinf", "dual",   2, 0, False, "pipeline"),
    ("c6_serial", "dual",   2, 8, False, "serial"),
]


def adb(*args, timeout=90):
    return subprocess.run([ADB, "-s", DEV, *args], capture_output=True, text=True, timeout=timeout)


def main():
    os.makedirs(LOCAL_DIR, exist_ok=True)
    adb("shell", "svc", "power", "stayon", "true")
    adb("shell", "pm", "grant", PKG, "android.permission.CAMERA")
    results = []
    for tag, mode, thr, cap, i8, cap_mode in CONFIGS:
        print(f"=== {tag}: mode={mode} threads={thr} queue={cap} int8={i8} capture={cap_mode}", flush=True)
        adb("shell", "am", "force-stop", PKG)
        time.sleep(1)
        adb("shell", "am", "start", "-n", f"{PKG}/.MainActivity",
            "--es", "config", tag,
            "--ei", "seconds", str(SECS),
            "--ei", "threads", str(thr),
            "--ei", "queue", str(cap),
            "--ez", "int8", "true" if i8 else "false",
            "--es", "mode", mode,
            "--es", "capture", cap_mode)
        time.sleep(SECS + 7)
        listing = adb("shell", "ls", "-t", REMOTE_DIR)
        files = [f for f in listing.stdout.split() if f.startswith(f"run_{tag}_")]
        if not files:
            print(f"    !! 没有生成 {tag} 的 CSV", flush=True)
            results.append((tag, None))
            continue
        newest = files[0]
        local = os.path.join(LOCAL_DIR, newest)
        adb("pull", f"{REMOTE_DIR}/{newest}", local, timeout=120)
        ok = os.path.exists(local)
        size = os.path.getsize(local) if ok else 0
        print(f"    -> {newest} ({size} bytes)", flush=True)
        results.append((tag, local if ok else None))
    print("\n完成：")
    for tag, path in results:
        print(f"  {tag:10s} {'OK ' + str(os.path.getsize(path)) + 'B' if path else 'FAIL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())