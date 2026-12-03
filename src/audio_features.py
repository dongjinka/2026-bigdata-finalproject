"""신호 기반 품질 지표 (Spark와 무관한 순수 numpy 함수 → 단독 테스트 가능).

비싼 연산(디코딩, 프레임 에너지)은 여기서 한 번만 하고,
'불량' 판정 임계값은 Spark SQL에서 적용 → 기준을 바꿔도 재계산 불필요.
"""
import io

import numpy as np
import soundfile as sf

FEATURE_SCHEMA = (
    "sample_rate int, channels int, duration double, peak double, rms_dbfs double, "
    "clip_ratio double, silence_ratio double, snr_db double, "
    "lead_silence double, trail_silence double, error string"
)
FEATURE_COLS = [c.split()[0] for c in FEATURE_SCHEMA.split(", ")]

WIN_S, HOP_S = 0.025, 0.010   # 25ms 창, 10ms 간격
EPS = 1e-10


def frame_db(x: np.ndarray, sr: int) -> np.ndarray:
    """프레임별 에너지(dBFS)."""
    win, hop = int(WIN_S * sr), int(HOP_S * sr)
    if len(x) < win:
        return np.array([10 * np.log10(np.mean(x ** 2) + EPS)])
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    return 10 * np.log10(np.mean(frames ** 2, axis=1) + EPS)


def compute(audio: bytes) -> dict:
    try:
        x, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
    except Exception as e:  # 손상 파일도 행으로 남겨 집계에 포함
        return {**dict.fromkeys(FEATURE_COLS), "error": f"{type(e).__name__}: {e}"[:200]}
    ch = x.shape[1]
    x = x.mean(axis=1)
    n = len(x)
    if n == 0:
        return {**dict.fromkeys(FEATURE_COLS), "sample_rate": sr, "channels": ch, "duration": 0.0, "error": "empty"}

    db = frame_db(x, sr)
    # 무음 기준: 가장 큰 프레임보다 35dB 낮거나 -55dBFS 미만
    thr = max(db.max() - 35.0, -55.0)
    voiced = db >= thr
    idx = np.flatnonzero(voiced)
    lead = idx[0] * HOP_S if len(idx) else n / sr
    trail = (len(db) - 1 - idx[-1]) * HOP_S if len(idx) else n / sr

    return {
        "sample_rate": int(sr),
        "channels": int(ch),
        "duration": n / sr,
        "peak": float(np.abs(x).max()),
        "rms_dbfs": float(10 * np.log10(np.mean(x ** 2) + EPS)),
        "clip_ratio": float(np.mean(np.abs(x) >= 0.99)),
        "silence_ratio": float(1 - voiced.mean()),
        # 잡음 바닥(하위 10% 프레임) 대비 음성(상위 5% 프레임) 에너지 차 → SNR 근사
        "snr_db": float(np.percentile(db, 95) - np.percentile(db, 10)),
        "lead_silence": float(lead),
        "trail_silence": float(trail),
        "error": None,
    }
