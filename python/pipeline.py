from __future__ import annotations

import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

try:
    import soundfile as sf
except ImportError:
    sf = None

SR = 44100            # модель MDX обучена на 44100 Гц
N_FFT = 6144          # параметры UVR-MDX-NET-Inst_HQ_3
HOP = 1024
DIM_F = 3072
SEG_FRAMES = 256      # кадров STFT в сегменте
CHUNK = HOP * (SEG_FRAMES - 1)      # 261120 сэмплов (~5.9 c)
TRIM = N_FFT // 2                   # 3072
GEN_SIZE = CHUNK - 2 * TRIM          # шаг чанков с учётом полей
OVERLAP = 0.25                      # перекрытие чанков
COMPENSATE = 1.035                  # компенсация MDX-модели
MAX_BYTES_PITCH = 8_000_000         # страховка от гигантских pitch.json

# YIN
PITCH_FMIN = 70.0
PITCH_FMAX = 900.0
PITCH_FRAME = 2048
PITCH_HOP = 512                      # hop ≈ 0.0116 c


ROOT = Path(os.environ.get("KARAOKE_ROOT", str(Path(__file__).resolve().parent.parent)))
MODEL_PATH = Path(
    os.environ.get(
        "KARAOKE_MODEL_PATH",
        str(ROOT / "storage" / "models" / "UVR-MDX-NET-Inst_HQ_3.onnx"),
    )
)

def write_status(track_dir: Path, stage: str, progress: float, message: str | None = None) -> None:
    payload = {"stage": stage, "progress": round(min(max(progress, 0.0), 1.0), 3)}
    if message:
        payload["message"] = message
    tmp = track_dir / "status.json.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(track_dir / "status.json")


def write_result(track_dir: Path, payload: dict) -> None:
    tmp = track_dir / "result.json.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(track_dir / "result.json")

def load_source(path: Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        mix = np.repeat(data, 2, axis=1)
    elif data.shape[1] >= 2:
        mix = data[:, :2]
    else:
        raise ValueError("Пустой аудиофайл")

    if sr != SR:
        mix_t = resample_stereo(mix.T, sr, SR).astype(np.float32)
        mix = mix_t.T
        sr = SR

    if mix.shape[0] < SR // 2:
        raise ValueError("Трек короче 0,5 секунды")
    return mix.T.copy(), sr  # (2, N)


def resample_stereo(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Ресемплинг (2, N) без librosa, если scipy доступен."""
    try:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr_from, sr_to)
        return resample_poly(x, sr_to // g, sr_from // g, axis=1)
    except ImportError:
        import librosa  # noqa: F401
        return np.stack([librosa.resample(x[i], orig_sr=sr_from, target_sr=sr_to) for i in range(2)])


_WINDOW = np.hanning(N_FFT + 1)[:-1].astype(np.float32)


def stft_like_torch(x: np.ndarray) -> np.ndarray:
    """(2, L) -> (2, 3073, T) — эмуляция torch.stft(center=True, pad_mode='reflect')."""
    pad = N_FFT // 2
    xp = np.pad(x, ((0, 0), (pad, pad)), mode="reflect")
    n = xp.shape[1]
    nframes = 1 + (n - N_FFT) // HOP
    out = np.empty((2, N_FFT // 2 + 1, nframes), np.complex64)
    for i in range(nframes):
        seg = xp[:, i * HOP : i * HOP + N_FFT] * _WINDOW
        out[:, :, i] = np.fft.rfft(seg, axis=1)
    return out


def istft_like_torch(z: np.ndarray, out_len: int) -> np.ndarray:
    """(2, F, T) -> (2, out_len) — обратное преобразование (COLA)."""
    frames = z.shape[2]
    n = N_FFT + (frames - 1) * HOP
    x = np.zeros((2, n), np.float64)
    norm = np.zeros(n, np.float64)
    for i in range(frames):
        s = np.fft.irfft(z[:, :, i], n=N_FFT, axis=1) * _WINDOW
        x[:, i * HOP : i * HOP + N_FFT] += s
        norm[i * HOP : i * HOP + N_FFT] += _WINDOW * _WINDOW
    x /= np.maximum(norm, 1e-10)
    return x[:, N_FFT // 2 : N_FFT // 2 + out_len]


def mdx_demix(sess, mix: np.ndarray, progress_cb=None) -> np.ndarray:
    """Разделение (2, N) -> (2, N) инструментал. Точная схема audio-separator."""
    n = mix.shape[1]
    pad = GEN_SIZE + TRIM - (n % GEN_SIZE)
    mixture = np.concatenate(
        (np.zeros((2, TRIM), np.float32), mix, np.zeros((2, pad), np.float32)), axis=1
    )

    step = int((1 - OVERLAP) * CHUNK)
    result = np.zeros((2, mixture.shape[1]), np.float32)
    divider = np.zeros(mixture.shape[1], np.float32)

    positions = list(range(0, mixture.shape[1], step))
    for idx, i in enumerate(positions):
        start, end = i, min(i + CHUNK, mixture.shape[1])
        cur = end - start
        window = np.hanning(cur).astype(np.float32)

        part = mixture[:, start:end]
        if end != i + CHUNK:
            part = np.concatenate((part, np.zeros((2, i + CHUNK - end), np.float32)), axis=-1)

        z = stft_like_torch(part)[:, :DIM_F, :]
        x = np.zeros((4, DIM_F, z.shape[2]), np.float32)
        x[0] = z[0].real
        x[1] = z[0].imag
        x[2] = z[1].real
        x[3] = z[1].imag
        x[:, :3, :] = 0.0  # подавление инфраниза (как в audio-separator)

        y = sess.run(None, {"input": x[None]})[0][0]

        zr = np.zeros((2, N_FFT // 2 + 1, y.shape[2]), np.complex64)
        zr[0, :DIM_F] = y[0] + 1j * y[1]
        zr[1, :DIM_F] = y[2] + 1j * y[3]
        out = istft_like_torch(zr, part.shape[1])[:, :cur]

        result[:, start:end] += out * window
        divider[start:end] += window

        if progress_cb:
            progress_cb(idx + 1, len(positions))

    out = (result / np.maximum(divider, 1e-8))[:, TRIM:-TRIM]
    return out[:, :n]


def separate_ai(track_dir: Path, mix: np.ndarray, on_progress=None) -> tuple[np.ndarray, np.ndarray, str | None]:
    """Минус нейросетью. Возвращает (instrumental, vocals, warning)."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])

    peak = float(np.abs(mix).max())
    scale = max(peak, 0.5)  # тихие треки подтягиваем, громкие — оставляем
    mix_n = (mix / scale).astype(np.float32)

    instrumental = mdx_demix(sess, mix_n, on_progress) * scale
    # вокал — вычитанием (secondary stem в терминологии audio-separator)
    vocals = (-instrumental * COMPENSATE) + mix

    instrumental = np.clip(instrumental, -1.0, 1.0)
    vocals = np.clip(vocals, -1.0, 1.0)
    return instrumental.astype(np.float32), vocals.astype(np.float32), None


def separate_dsp(mix: np.ndarray) -> tuple[np.ndarray, np.ndarray, str | None]:
    """Фолбэк: караоке-минус через полосовой фильтр центрального канала."""
    from scipy.signal import butter, sosfiltfilt

    mid = ((mix[0] + mix[1]) / 2).astype(np.float64)
    sos = butter(6, [300.0 / (SR / 2), 3400.0 / (SR / 2)], btype="band", output="sos")
    vocal = sosfiltfilt(sos, mid).astype(np.float32) * 0.85
    vocals = np.stack([vocal, vocal])
    instrumental = np.clip(mix - vocals, -1.0, 1.0)
    warning = (
        "Нейросеть недоступна: минус собран упрощённым DSP-методом (полоса 300–3400 Гц "
        "из центрального канала). Качество ниже нейросетевого."
    )
    return instrumental.astype(np.float32), vocals.astype(np.float32), warning


# ----------------------------------------------------------------------------
# YIN-анализ мелодии вокала
# ----------------------------------------------------------------------------


def analyse_pitch(vocals: np.ndarray) -> dict:
    """Контур мелодии {t, midi, hop} — только озвученные кадры."""
    mono = vocals.mean(axis=0)
    hop_sec = PITCH_HOP / SR
    n_frames = 1 + (len(mono) - PITCH_FRAME) // PITCH_HOP

    try:
        import librosa

        f0 = librosa.yin(
            y=mono, fmin=PITCH_FMIN, fmax=PITCH_FMAX, sr=SR,
            frame_length=PITCH_FRAME, hop_length=PITCH_HOP,
        )[:n_frames]
        rms = librosa.feature.rms(
            y=mono, frame_length=PITCH_FRAME, hop_length=PITCH_HOP
        )[0][:n_frames]
    except ImportError:
        f0, rms = yin_numpy(mono)[:n_frames], rms_numpy(mono)[:n_frames]

    voiced = (
            np.isfinite(f0)
            & (f0 >= PITCH_FMIN)
            & (f0 <= PITCH_FMAX)
            & (rms > max(0.01, 0.05 * float(rms.max(initial=0.0))))
    )
    idx = np.nonzero(voiced)[0]
    if idx.size == 0:
        return {"t": [], "midi": [], "hop": round(hop_sec, 5)}

    f0v = f0[idx]
    midi = 69.0 + 12.0 * np.log2(np.maximum(f0v, 1e-6) / 440.0)
    midi = medfilt(midi, 5)  # снятие одиночных октавных выбросов

    # прореживание: не чаще ~80 точек/с достаточно (и JSON компактнее)
    thin = max(1, int(0.01 / hop_sec))
    take = slice(None, None, thin)

    t = (idx[take] * PITCH_HOP / SR).round(4).tolist()
    m = np.clip(midi[take], 12, 108).round(3).tolist()
    return {"t": t, "midi": m, "hop": round(hop_sec * thin, 5)}


def medfilt(x: np.ndarray, k: int) -> np.ndarray:
    """Медианный фильтр без scipy."""
    if k < 2:
        return x
    half = k // 2
    padded = np.pad(x, half, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k)
    return np.median(windows, axis=-1)


def rms_numpy(x: np.ndarray) -> np.ndarray:
    n = 1 + (len(x) - PITCH_FRAME) // PITCH_HOP
    out = np.empty(n, np.float32)
    for i in range(n):
        seg = x[i * PITCH_HOP : i * PITCH_HOP + PITCH_FRAME]
        out[i] = np.sqrt(np.mean(seg * seg)) if seg.size else 0.0
    return out


def yin_numpy(x: np.ndarray) -> np.ndarray:
    """YIN на чистом numpy (фолбэк без librosa). Возвращает f0 по кадрам."""
    n = 1 + (len(x) - PITCH_FRAME) // PITCH_HOP
    f0 = np.zeros(n, np.float64)
    tau_min = max(2, int(SR / PITCH_FMAX))
    tau_max = min(PITCH_FRAME - 2, int(SR / PITCH_FMIN))
    threshold = 0.15
    for i in range(n):
        frame = x[i * PITCH_HOP : i * PITCH_HOP + PITCH_FRAME].astype(np.float64)
        frame = frame - frame.mean()
        if np.sqrt(np.mean(frame * frame)) < 0.004:
            continue
        # разностная функция через автокорреляцию (FFT)
        nfft = 1
        while nfft < 2 * PITCH_FRAME:
            nfft <<= 1
        spec = np.fft.rfft(frame, nfft)
        corr = np.fft.irfft(spec * np.conj(spec), nfft)[: PITCH_FRAME]
        power = np.concatenate(([0.0], np.cumsum(frame * frame)))
        d = np.empty(tau_max + 1)
        for tau in range(tau_min, tau_max + 1):
            e0 = power[PITCH_FRAME - tau]
            e1 = power[PITCH_FRAME] - power[tau]
            d[tau] = e0 + e1 - 2 * corr[tau]
        cmndf = np.empty(tau_max + 1)
        run = 0.0
        for tau in range(tau_min, tau_max + 1):
            run += d[tau]
            cmndf[tau] = d[tau] * (tau - tau_min + 1) / run if run > 1e-12 else 1.0
        tau = -1
        for t in range(tau_min, tau_max + 1):
            if cmndf[t] < threshold:
                tt = t
                while tt + 1 <= tau_max and cmndf[tt + 1] < cmndf[tt]:
                    tt += 1
                tau = tt
                break
        if tau < 0:
            tau = tau_min + int(np.argmin(cmndf[tau_min : tau_max + 1]))
            if cmndf[tau] > 0.45:
                continue
        # параболическая интерполяция
        if tau_min < tau < tau_max:
            s0, s1, s2 = cmndf[tau - 1], cmndf[tau], cmndf[tau + 1]
            den = 2 * (2 * s1 - s2 - s0)
            if abs(den) > 1e-12:
                tau = tau + (s2 - s0) / den
        freq = SR / tau
        if PITCH_FMIN <= freq <= PITCH_FMAX:
            f0[i] = freq
    return f0

def encode_mp3(wav_path: Path, mp3_path: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-i", str(wav_path), "-codec:a", "libmp3lame", "-qscale:a", "2", str(mp3_path)],
        check=True,
    )

def main() -> int:
    if len(sys.argv) < 2:
        print("usage: pipeline.py <trackId>", file=sys.stderr)
        return 2
    track_id = sys.argv[1]
    track_dir = Path.cwd()
    if not (track_dir / "source.wav").exists():
        write_result(track_dir, {"ok": False, "error": "source.wav не найден"})
        return 1

    try:
        if sf is None:
            raise RuntimeError("не установлен пакет soundfile")
        write_status(track_dir, "queue", 0.03, "Трек в очереди")

        # 1. Загрузка
        mix, sr = load_source(track_dir / "source.wav")
        duration = mix.shape[1] / SR

        # 2. Разделение
        write_status(track_dir, "separation", 0.06, "Отделяем минус от вокала")

        mode = "dsp"
        warning = None
        instrumental = vocals = None

        if MODEL_PATH.exists():
            try:
                def on_sep(done, total):
                    write_status(
                        track_dir, "separation",
                        0.06 + 0.54 * done / max(total, 1),
                        f"Нейросеть MDX-Net: сегмент {done}/{total}",
                        )

                instrumental, vocals, warning = separate_ai(track_dir, mix, on_sep)
                mode = "ai"
            except Exception as e:  # noqa: BLE001 — любой сбой уводит в фолбэк
                warning = f"Нейросеть недоступна ({e.__class__.__name__}), используется DSP-метод"
                instrumental, vocals, warning2 = separate_dsp(mix)
                warning = warning2 or warning
        else:
            instrumental, vocals, warning2 = separate_dsp(mix)
            warning = warning2 or warning

        sf.write(track_dir / "instrumental.wav", instrumental.T, SR, subtype="PCM_16")
        sf.write(track_dir / "vocals.wav", vocals.T, SR, subtype="PCM_16")

        # 3. Мелодия
        write_status(track_dir, "pitch", 0.65, "Анализируем мелодию вокала")
        pitch = analyse_pitch(vocals)
        (track_dir / "pitch.json").write_text(
            json.dumps(pitch, ensure_ascii=False), encoding="utf-8"
        )

        # 4. Кодирование
        write_status(track_dir, "encode", 0.8, "Кодируем mp3")
        encode_mp3(track_dir / "instrumental.wav", track_dir / "instrumental.mp3")
        write_status(track_dir, "encode", 0.92)
        encode_mp3(track_dir / "vocals.wav", track_dir / "vocals.mp3")

        # 5. Готово
        write_status(track_dir, "done", 1.0)
        write_result(track_dir, {
            "ok": True,
            "mode": mode,
            "durationSec": round(duration, 3),
            "warning": warning,
        })
        return 0

    except subprocess.CalledProcessError as e:
        write_result(track_dir, {"ok": False, "error": f"Ошибка ffmpeg (код {e.returncode})"})
        return 1
    except Exception as e:  # noqa: BLE001
        traceback.print_exc(file=sys.stderr)
        write_result(track_dir, {"ok": False, "error": f"{e.__class__.__name__}: {e}"[:500]})
        return 1


if __name__ == "__main__":
    sys.exit(main())
