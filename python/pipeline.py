from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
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


def mdx_demix_streamed(sess, mix: np.ndarray, tmp_dir, progress_cb=None) -> np.ndarray:
    """Потоковое разделение для длинных треков: результат пишем в memmap
    на диске, в памяти держим только текущий чанк. Математика та же,
    что в mdx_demix (окна Ханна + нормировка делителем).

    mdx_demix на 6-минутном треке съедает ~2 ГБ (result+divider+смеси
    на весь трек в RAM) и падает по OOM — проверено на 4 ГБ машине.
    Здесь пиковая память не зависит от длины трека (~250 МБ).
    """
    n = mix.shape[1]
    pad = GEN_SIZE + TRIM - (n % GEN_SIZE)
    total = n + pad + 2 * TRIM

    fd_instr = tmp_dir / "instr.tmp"
    fd_div = tmp_dir / "div.tmp"
    result = np.memmap(fd_instr, dtype=np.float32, mode="w+", shape=(2, total))
    divider = np.memmap(fd_div, dtype=np.float32, mode="w+", shape=(total,))
    result[:] = 0.0
    divider[:] = 0.0

    step = int((1 - OVERLAP) * CHUNK)
    positions = list(range(0, total, step))

    def padded_slice(lo: int, hi: int) -> np.ndarray:
        """mixture[lo:hi], где mixture = [zeros(TRIM) | mix | zeros(pad)] —
        без материализации всего паддированного сигнала в памяти."""
        out = np.zeros((2, hi - lo), np.float32)
        s = max(lo, TRIM)
        e = min(hi, TRIM + n)
        if e > s:
            out[:, s - lo:e - lo] = mix[:, s - TRIM:e - TRIM]
        return out

    for idx, i in enumerate(positions):
        start, end = i, min(i + CHUNK, total)
        cur = end - start
        window = np.hanning(cur).astype(np.float32)

        part = padded_slice(start, end)
        if cur < CHUNK:
            part = np.concatenate((part, np.zeros((2, CHUNK - cur), np.float32)), axis=1)

        z = stft_like_torch(part)[:, :DIM_F, :]
        x = np.zeros((4, DIM_F, z.shape[2]), np.float32)
        x[0] = z[0].real
        x[1] = z[0].imag
        x[2] = z[1].real
        x[3] = z[1].imag
        x[:, :3, :] = 0.0

        y = sess.run(None, {"input": x[None]})[0][0]

        zr = np.zeros((2, N_FFT // 2 + 1, y.shape[2]), np.complex64)
        zr[0, :DIM_F] = y[0] + 1j * y[1]
        zr[1, :DIM_F] = y[2] + 1j * y[3]
        out = istft_like_torch(zr, part.shape[1])[:, :cur]

        result[:, start:end] += out * window
        divider[start:end] += window

        if progress_cb:
            progress_cb(idx + 1, len(positions))

    result.flush()
    divider.flush()
    out = (result / np.maximum(divider, 1e-8))[:, TRIM:TRIM + n].astype(np.float32)
    del result, divider
    fd_instr.unlink(missing_ok=True)
    fd_div.unlink(missing_ok=True)
    return out


def separate_ai(track_dir: Path, mix: np.ndarray, on_progress=None) -> tuple[np.ndarray, np.ndarray, str | None]:
    """Минус нейросетью. Возвращает (instrumental, vocals, warning).

    Треки длиннее ~4 минут делим потоковым вариантом (memmap на диске):
    обычный mdx_demix держит результат и делитель всего трека в RAM
    и на 6-минутном треке падает по OOM (проверено: MemoryError на 1.8 ГБ).
    """
    import onnxruntime as ort

    so = ort.SessionOptions()
    # без арены: ORT держит освобождённые тензоры в своей куче (на 6-минутном
    # треке арена распухла до 2.4 ГБ при реальном использовании в разы меньше —
    # и пайплайн умирает по OOM). Без арены память возвращается ОС.
    so.enable_cpu_mem_arena = False
    sess = ort.InferenceSession(str(MODEL_PATH), sess_options=so, providers=["CPUExecutionProvider"])

    peak = float(np.abs(mix).max())
    scale = max(peak, 0.5)  # тихие треки подтягиваем, громкие — оставляем
    mix_n = (mix / scale).astype(np.float32)

    seconds = mix.shape[1] / SR
    if seconds > 240:
        instrumental = mdx_demix_streamed(sess, mix_n, track_dir, on_progress) * scale
    else:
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

    # --- борьба с «фантомными нотами» на проигрышах -----------------------
    # MDX-сепарация пропускает в вокал остатки баса/бита; YIN тогда
    # уверенно находит периодическую высоту у ударных/басовой линии, и
    # на пиано-ролле возникают россыпи жёлтых нот там, где никто не поёт.
    # Проверено на реальном треке: 30 % точек контура ниже E3 (midi 52),
    # 96 % сегментов короче 0.15 с. Порог по RMS здесь не помогает —
    # остатки бита громче тихого пения. Два фильтра:
    # 1) точечная локальная медиана (окно ±0.12 с) должна лежать в
    #    певческом регистре E3..C6 (midi 52..84): басовый хвост в
    #    окружении баса умирает, вокал с вибрато остаётся;
    # 2) островки короче 0.06 с (одиночные YIN-пики) выбрасываем.
    # Смешанные серии «бас+голос» не страдают: фильтр по-точечный.
    if idx.size:
        t_pts = idx * hop_sec
        W = max(1, int(round(0.12 / hop_sec)))
        lo_i = np.searchsorted(t_pts, t_pts - 0.12)
        hi_i = np.searchsorted(t_pts, t_pts + 0.12)
        midi = np.asarray(midi)
        local_med = np.array([
            float(np.median(midi[max(0, a): b + 1])) if b > a else float(midi[k])
            for k, (a, b) in enumerate(zip(lo_i, hi_i))
        ])
        keep = (local_med >= 52.0) & (local_med <= 84.0)
        # выбрасываем островки < 0.06 с
        ki = np.nonzero(keep)[0]
        i = 0
        while i < ki.size:
            j = i
            while j + 1 < ki.size and ki[j + 1] - ki[i] <= max(2, int(0.14 / hop_sec)):
                j += 1
            if (ki[j] - ki[i]) * hop_sec < 0.06:
                keep[ki[i]: ki[j] + 1] = False
            i = j + 1
        if keep.any():
            idx = idx[keep]
            midi = midi[keep]
        else:
            # совсем ничего не осталось — лучше пустой контур, чем мусор:
            # клиент покажет «опорная мелодия недоступна»
            return {"t": [], "midi": [], "hop": round(hop_sec, 5)}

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

# ----------------------------------------------------------------------------
# Пословное выравнивание текста по вокалу (подкоманда «align»)
#
# LRC (в том числе из онлайн-баз) содержит только построчные метки, поэтому
# слова внутри строки приходится раскладывать по слогам — на живом пении это
# выглядит как случайная подсветка. Здесь мы делаем по-настоящему: распознаём
# отделённый вокал (faster-whisper, только CPU, без torch) с пословными
# таймингами и нечётко (Needleman–Wunsch + Левенштейн) привязываем слова
# текста к распознанным моментам пения. Слова, которые не удалось распознать,
# интерполируются между надёжными «якорями».
#
# Вход:  lyrics.json  {lines: [{text, start, end}, ...]}  — пишет сервер
#        vocals.wav   — вокальный стем после MDX-Net
# Выход: alignment.json  {ok, engine, coverage, lines: [{index, start, end,
#                        words: [{text, start, end}]}]}
#        align_status.json {stage, progress, message}
# ----------------------------------------------------------------------------

ALIGN_MIN_COVERAGE = 0.30   # ниже — предупреждение о частичном распознавании
ALIGN_SIM_MIN = 0.55         # порог похожести слова для «якоря»
ALIGN_GAP_PENALTY = 0.35     # штраф NW за пропуск слова
ALIGN_MAX_WORD_SEC = 2.5     # whispers иногда даёт абсурдные длительности
ALIGN_SYLL_SEC = 0.45        # оценка «секунд на слог» для интерполяции
# Насколько якорь может выйти за пределы окна своей строки LRC (с).
# Метки строк LRC в целом верны (±1 с), а whisper любит «пропевать»
# слова соседних строк с перекрытием — такие якоря отбрасываем.
ALIGN_LINE_TOLERANCE = 3.0

# Версия алгоритма выравнивания: пишется в alignment.json (pipelineVersion)
# и в сообщения статуса — по ней легко проверить, что выполняется именно
# этот, обновлённый pipeline, а не старая копия из другого места.
PIPELINE_VERSION = "3-never-fail"

_VOWELS_RE = re.compile(r"[аеёиоуыэюяaeiouyàéèüöä]", re.IGNORECASE)


def write_align_status(track_dir: Path, stage: str, progress: float, message: str | None = None) -> None:
    payload = {
        "stage": stage,
        "progress": round(min(max(progress, 0.0), 1.0), 3),
    }
    if message:
        payload["message"] = message
    tmp = track_dir / "align_status.json.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(track_dir / "align_status.json")


def write_alignment(track_dir: Path, payload: dict) -> None:
    tmp = track_dir / "alignment.json.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(track_dir / "alignment.json")


def _norm_word(w: str) -> str:
    """Нормализация слова для сравнения: нижний регистр, без пунктуации."""
    w = w.lower().replace("ё", "е")
    return "".join(ch for ch in w if ch.isalnum())


def _syllables(word: str) -> int:
    m = _VOWELS_RE.findall(word.lower())
    return max(1, len(m))


def _spread_tokens(tokens: list[str], t0: float, t1: float) -> list[dict]:
    """Равномерно-слоговая раскладка слов строки в окно [t0, t1] —
    фолбэк, когда звук недоступен (soundfile нет в сборке), но есть
    метки строк LRC. Формат — как у основного пути (words-массив)."""
    if not tokens:
        return []
    weights = [_syllables(t) for t in tokens]
    total_w = sum(weights) or 1
    span = max(0.4, t1 - t0)
    out = []
    acc = 0.0
    for tok, w in zip(tokens, weights):
        s = t0 + span * acc / total_w
        acc += w
        e = t0 + span * acc / total_w
        out.append({
            "text": tok,
            "start": round(s, 3),
            "end": round(max(s + 0.12, e), 3),
        })
    return out


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[len(b)]


def _similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return 1.0 - _levenshtein(a, b) / max(len(a), len(b))


def _align_nw(
        a: list[str], b: list[str],
        a_win: list[tuple[float, float]] | None = None,
        b_time: list[tuple[float, float]] | None = None,
) -> list[tuple[int, int]]:
    """Needleman–Wunsch: пары индексов (текст, вокал) похожих слов.
    Монотонность по обеим последовательностям гарантирует правильный порядок.

    Если переданы окна строк LRC (a_win) и тайминги слов распознавания
    (b_time), кандидат-пара дополнительно оценивается по близости к метке
    строки: whisper на реальном пении регулярно «перепевает» слова соседних
    строк со сдвигом в секунды, и без привязки к LRC такие пары уводят
    целые строки далеко от их настоящего места.
    """
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return []
    # score >= 0 только для похожих слов; непохожие склеивать невыгодно
    NEG = -1.0
    # кэш похожести: в песне много повторов, а матрица n×m считается целиком
    sim_cache: dict[tuple[str, str], float] = {}

    def sim(x: str, y: str) -> float:
        key = (x, y)
        s = sim_cache.get(key)
        if s is None:
            s = _similarity(x, y)
            sim_cache[key] = s
        return s

    def line_bonus(i: int, j: int) -> float:
        """Оценка «это слово поётся в окне своей строки LRC?».
        Пары, попадающие в окно строки, получают бонус до +1.0; промах
        дальше tolerance — нарастающий штраф (за окно — прочь)."""
        if a_win is None or b_time is None:
            return 0.0
        if i >= len(a_win):
            return 0.0
        ls, le = a_win[i]
        ws, we = b_time[j]
        # центр слова относительно окна строки
        mid = (ws + we) / 2.0
        if ls <= mid <= le:
            return 1.0
        d = (ls - mid) if mid < ls else (mid - le)
        if d <= ALIGN_LINE_TOLERANCE:
            return 1.0 - 0.25 * (d / ALIGN_LINE_TOLERANCE)  # мягкий спад
        # слово явно из другой фразы — активно не хотим такую пару
        return -(d - ALIGN_LINE_TOLERANCE) * 0.5

    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    tb = [[0] * (m + 1) for _ in range(n + 1)]  # 1=diag, 2=up, 3=left
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] - ALIGN_GAP_PENALTY
        tb[i][0] = 2
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] - ALIGN_GAP_PENALTY
        tb[0][j] = 3
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            s = sim(ai, b[j - 1])
            pair = s - ALIGN_SIM_MIN + 0.05 if s >= ALIGN_SIM_MIN else NEG
            pair += line_bonus(i - 1, j - 1)
            d = dp[i - 1][j - 1] + pair
            u = dp[i - 1][j] - ALIGN_GAP_PENALTY
            l = dp[i][j - 1] - ALIGN_GAP_PENALTY
            if d >= u and d >= l:
                dp[i][j], tb[i][j] = d, 1
            elif u >= l:
                dp[i][j], tb[i][j] = u, 2
            else:
                dp[i][j], tb[i][j] = l, 3
    pairs: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        t = tb[i][j] if (i > 0 and j > 0) else (2 if i > 0 else 3)
        if t == 1:
            if sim(a[i - 1], b[j - 1]) >= ALIGN_SIM_MIN:
                pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif t == 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


_VOCAL_ACT_CACHE: dict[str, tuple[np.ndarray, int, np.ndarray]] = {}


def _vocal_activity(
        vocals_path: Path, t0: float, t1: float, full: bool = False
) -> list[tuple[float, float]]:
    """Озвученные отрезки вокала в [t0, t1] по RMS (окно 50 мс).

    Сегменты кэшируются на весь трек: интерполяция вызывает это для
    каждой строки без якорей, а перечитывать wav (десятки МБ) на каждый
    вызов — минуты лишней работы. full=True возвращает сегменты всего
    трека (для раскладки строк без меток LRC)."""
    key = str(vocals_path)
    cached = _VOCAL_ACT_CACHE.get(key)
    if cached is None:
        try:
            data, sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
            mono = data.mean(axis=1)
            win = max(128, int(sr * 0.05))
            n = mono.size // win
            if n < 2:
                cached = (np.zeros(0), 0, np.zeros(0))
            else:
                rms = np.sqrt(np.mean(mono[: n * win].reshape(n, win) ** 2, axis=1))
                # порог «есть голос»: тихое пение (интро без барабанов)
                # имеет RMS в разы ниже медианы громкого — берём мягкий
                # порог от нижних перцентилей, иначе первые строки
                # остаются без «своего» пения (проверено на Night Witches:
                # интро 0.5–8.5 с терялось при пороге по p75)
                noise = float(np.percentile(rms, 20))
                loud = float(np.percentile(rms, 85))
                thr = max(0.006, noise * 0.6 + loud * 0.06)
                cached = (rms, win, np.array([thr], np.float32))
        except Exception:  # noqa: BLE001 — грубая эвристика, не критично
            cached = (np.zeros(0), 0, np.zeros(0))
        _VOCAL_ACT_CACHE[key] = cached
    rms, win, meta = cached
    if rms.size == 0:
        return []
    thr = float(meta[0])
    hop = 0.05  # окно RMS фиксировано ~50 мс (win ≈ 0.05·sr)

    lo = max(0, int(t0 / hop) - 1)
    hi = min(rms.size, int(t1 / hop) + 1)
    out: list[tuple[float, float]] = []
    cur: list[float] | None = None
    for k in range(lo, hi):
        r = rms[k]
        t_start = k * hop
        if r > thr:
            if cur and t_start - cur[1] <= 0.12:
                cur[1] = t_start + hop
            else:
                if cur:
                    out.append((cur[0], cur[1]))
                cur = [t_start, t_start + hop]
        elif cur:
            out.append((cur[0], cur[1]))
            cur = None
    if cur:
        out.append((cur[0], cur[1]))
    return [s for s in out if s[1] - s[0] >= 0.12]


def _vocal_phrases(vocals_path: Path) -> list[tuple[float, float]]:
    """Фразы пения всего трека: RMS-активные отрезки, слитые с допуском
    паузы 0.6 с. «Строка песни» поётся внутри такой фразы или подряд
    нескольких; пустые паузы (проигрыши, соло) между фразами не заняты
    словами — это и защищает от «равномерной растяжки по всей песне».

    Фразы длиннее 12 с режем по локальным провалам RMS (ниже 35 %
    локальной медианы окном ±4 с): непрерывный бэк-вокал/подпевка,
    оставшиеся в vocals.wav, иначе образуют «фразы» по 168 с —
    и строки расползаются по проигрышам (проверено на реальном треке)."""
    segs = _vocal_activity(vocals_path, 0.0, 1e9, full=True)
    phrases: list[tuple[float, float]] = []
    for s0, s1 in segs:
        if phrases and s0 - phrases[-1][1] <= 0.6:
            phrases[-1] = (phrases[-1][0], max(phrases[-1][1], s1))
        else:
            phrases.append((s0, s1))
    return _split_long_phrases(vocals_path, phrases)


def _split_long_phrases(
        vocals_path: Path, phrases: list[tuple[float, float]],
        max_len: float = 12.0, min_pause: float = 0.4,
) -> list[tuple[float, float]]:
    """Режет фразы длиннее max_len в точках локальных провалов RMS.
    Провал — окно 50 мс с RMS < 35 % медианы соседних ±4 с. Режем в
    середине самого глубокого провала; если провалов нет — оставляем
    как есть (тогда сработает слоговая «шапка» строки)."""
    if not any(p1 - p0 > max_len for p0, p1 in phrases):
        return phrases
    try:
        import soundfile as _sf
        data, sr = _sf.read(str(vocals_path), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
    except Exception:  # noqa: BLE001 — без звука резать нечем
        return phrases
    win = max(128, int(sr * 0.05))
    n = mono.size // win
    if n < 10:
        return phrases
    rms = np.sqrt(np.mean(mono[: n * win].reshape(n, win) ** 2, axis=1))
    hop = win / sr
    k4 = max(1, int(4.0 / hop))

    def cut_points(p0: float, p1: float) -> list[float]:
        i0, i1 = int(p0 / hop), int(p1 / hop)
        cuts: list[float] = []
        i = i0
        while i < i1:
            # ищем следующий провал
            j = i
            while j < i1 and rms[j] >= 0.35 * float(np.median(rms[max(0, j - k4): j + k4 + 1])):
                j += 1
            if j >= i1:
                break
            # провал длится?
            e = j
            while e < i1 and rms[e] < 0.35 * float(np.median(rms[max(0, e - k4): e + k4 + 1])):
                e += 1
            if (e - j) * hop >= min_pause and j > i0:
                cuts.append((j + e) / 2 * hop)
            i = e if e > j else j + 1
        return cuts

    out: list[tuple[float, float]] = []
    for p0, p1 in phrases:
        if p1 - p0 <= max_len:
            out.append((p0, p1))
            continue
        pts = cut_points(p0, p1)
        prev = p0
        for c in pts:
            if c - prev >= 1.0:
                out.append((prev, c))
                prev = c
        if p1 - prev >= 0.3:
            out.append((prev, p1))
    return out


def _assign_lines_to_phrases(
        flat: list[dict], anchors: dict[int, dict],
        phrases: list[tuple[float, float]], duration: float,
) -> dict[int, tuple[float, float]]:
    """Каждой строке текста — временное окно внутри реального пения.

    Режим «вокал ведёт» (текст без меток LRC). Песня поётся по порядку:
      • общий «певческий бюджет» = суммарная длительность фраз пения;
      • строки делят этот бюджет ПРОПОРЦИОНАЛЬНО слоговому весу —
        длинная строка получает больше времени, короткая меньше,
        проигрыши не съедают ничьё время (это и есть защита от
        «равномерной растяжки по всей песне»);
      • затем окна распределяются по фразам последовательно, с курсором,
        который двигается только вперёд;
      • якорь whisper может уточнить положение окна внутри своей фразы
        (прижать к реально спетому слову), но не может нарушить порядок
        (мусорное распознавание в проигрыше уводило строку 0 на 11 с —
        проверено).
    Возвращает {li: (lo, hi)} — окно для раскладки слов строки.
    """
    by_line: dict[int, list[int]] = {}
    for i, f in enumerate(flat):
        by_line.setdefault(f["li"], []).append(i)
    li_list = sorted(by_line)

    if not phrases:
        n = max(1, len(li_list))
        step = (duration or 60.0) / n
        return {li: (li * step, (li + 1) * step) for li in li_list}

    # слоговые веса строк
    weights = {
        li: max(1.0, sum(_syllables(flat[i]["text"]) for i in by_line[li]))
        for li in li_list
    }
    total_w = sum(weights.values())

    # бюджет пения; паузы между фразами (проигрыши) в бюджет не входят
    sung = sum(p1 - p0 for p0, p1 in phrases)
    if sung <= 0:
        n = max(1, len(li_list))
        step = (duration or 60.0) / n
        return {li: (li * step, (li + 1) * step) for li in li_list}

    out: dict[int, tuple[float, float]] = {}
    cursor = 0.0
    ph_idx = 0
    for li in li_list:
        # сколько пения причитается этой строке
        share = sung * weights[li] / total_w
        # слоговая «шапка»: реальная строка поётся ~0.25–0.45 с на слог;
        # дольше — значит «пение» содержит непрерывный бэк-вокал/подпевку
        # (проверено на треке, где MDX оставил в вокале 168-секундную
        # «фразу» подпевки: строки расползались до 8.6 с, а их окна на
        # пиано-ролле захватывали проигрыши — «фантомные ноты»).
        natural = 1.2 + 0.33 * weights[li]
        share = max(0.4, min(share, natural, 12.0))

        # набираем share по фразам начиная с курсора
        lo = None
        remaining = share
        while ph_idx < len(phrases) and remaining > 0.0:
            p0, p1 = phrases[ph_idx]
            start = max(p0, cursor) if lo is None else cursor
            if lo is None:
                lo = start
            avail = p1 - start
            if avail <= 0:
                ph_idx += 1
                continue
            take = min(avail, remaining)
            cursor = start + take
            remaining -= take
            if take < avail:
                break  # во фразе осталось место для следующих строк
            ph_idx += 1
        if lo is None:
            # фразы кончились (не должно случаться: бюджет = сумме фраз)
            lo = min(cursor, max(0.0, (duration or 60.0) - share))
        hi = max(lo + 0.4, lo + share)

        # якорь внутри окна — прижимаем к реально спетому слову
        aa = [anchors[i] for i in by_line[li] if i in anchors]
        if aa:
            mid = (min(x["start"] for x in aa) + max(x["end"] for x in aa)) / 2.0
            if lo - 0.5 <= mid <= hi + 0.5:
                nlo = max(lo, min(mid - share * 0.35, hi - share * 0.5))
                nlo = min(nlo, max(lo, mid - share * 0.5))
                out[li] = (nlo, nlo + share)
                cursor = max(cursor, nlo + share)
                continue
        out[li] = (lo, hi)
        cursor = max(cursor, hi)
    return out


def _language_hint(lines: list[dict]) -> str | None:
    """Кириллица или латиница преобладает в тексте — подсказка whisper."""
    cyr = lat = 0
    for line in lines:
        for ch in line.get("text", ""):
            o = ord(ch)
            if 0x410 <= o <= 0x44F:
                cyr += 1
            elif 0x41 <= o <= 0x5A or 0x61 <= o <= 0x7A:
                lat += 1
    if cyr + lat < 10:
        return None
    if cyr > lat:
        return "ru"
    if lat > 2 * cyr:
        return "en"
    return None


def _load_audio_16k(path: Path) -> np.ndarray:
    """Читаем вокал в mono float32 16 кГц (без PyAV — на вход whisper)."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(int(sr), 16000)
        mono = resample_poly(mono, 16000 // g, int(sr) // g)
    return np.ascontiguousarray(mono, dtype=np.float32)


def _whisper_words(
        vocals_path: Path, lines: list[dict], duration: float, track_dir: Path
) -> tuple[list[dict], str | None]:
    """Пословные тайминги реального вокала (faster-whisper, CPU)."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        if getattr(sys, "frozen", False):
            raise RuntimeError(
                "эта сборка pipeline не включает распознавание вокала "
                "(faster-whisper) — пересоберите pipeline.py командой из "
                "desktop/prepare.js (--collect-all faster-whisper ctranslate2)"
            )
        raise RuntimeError(
            "не установлен пакет faster-whisper (pip install faster-whisper)"
        )

    model_name = os.environ.get("KARAOKE_WHISPER_MODEL", "base")
    device = os.environ.get("KARAOKE_WHISPER_DEVICE", "cpu")
    compute = os.environ.get("KARAOKE_WHISPER_COMPUTE", "int8")
    download_root = os.environ.get("KARAOKE_WHISPER_DIR") or None

    write_align_status(
        track_dir, "running", 0.12,
        f"Загружаем модель распознавания вокала «{model_name}» "
        "(первый запуск может скачать её из интернета)",
    )
    try:
        model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute,
            download_root=download_root,
            cpu_threads=min(8, os.cpu_count() or 4),
        )
    except Exception as e:  # noqa: BLE001 — модель может не скачаться (нет сети)
        raise RuntimeError(
            f"не удалось загрузить модель распознавания «{model_name}» "
            f"({e.__class__.__name__}: {e}). "
            "При первом запуске модель скачивается из интернета "
            "(huggingface.co). Для офлайн-работы положите её в "
            "desktop-resources/models/whisper-base (см. desktop/prepare.js) "
            "или укажите путь через KARAOKE_WHISPER_MODEL"
        )

    lang = _language_hint(lines)
    # ВАЖНО: без initial_prompt — с ним whisper лучше угадывает слова,
    # но заметно искажает тайминги первых слов сегментов (проверено
    # на тестовом вокале: до −1.9 с). Нечёткое сопоставление слов
    # в _align_nw само переживает огрехи распознавания.

    write_align_status(track_dir, "running", 0.2, "Распознаём вокал…")
    # подаём готовый массив (mono float32 16 кГц) — так не нужен PyAV,
    # нечувствительно к конфликтам версий av
    audio = _load_audio_16k(vocals_path)
    segments, info = model.transcribe(
        audio,
        language=lang,
        word_timestamps=True,
        beam_size=1,
        temperature=0,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 250},
        condition_on_previous_text=False,
    )

    words: list[dict] = []
    for seg in segments:
        if duration > 0:
            write_align_status(
                track_dir, "running", 0.2 + 0.6 * min(1.0, seg.end / duration)
            )
        for w in seg.words or []:
            raw = w.word or ""
            if re.fullmatch(r"[\[(].*[\])]", raw.strip()):
                continue  # теги вида [музыка] / (applause)
            t = _norm_word(raw)
            if not t or len(t) > 40:
                continue
            start, end = float(w.start), float(w.end)
            if not (start >= 0 and end > start):
                continue
            end = start + min(end - start, ALIGN_MAX_WORD_SEC)
            words.append({"text": t, "start": start, "end": end})

    # монотонность + дедупликация «петель» одинаковых слов
    clean: list[dict] = []
    last_end = -1.0
    last_text = ""
    for w in words:
        if w["start"] < last_end:
            w["start"] = last_end
        if w["end"] <= w["start"] + 0.01:
            w["end"] = w["start"] + 0.05
        if w["text"] == last_text and w["start"] - last_end < 0.02:
            continue
        clean.append(w)
        last_end = w["end"]
        last_text = w["text"]
    return clean, getattr(info, "language", lang)


def _interpolate_words(
        flat: list[dict], anchors: dict[int, dict], asr_words: list[dict], duration: float,
        line_starts: dict[int, float], line_ends: dict[int, float],
        vocals_path: Path | None = None,
) -> list[list[float] | None]:
    """Тайминги всех слов: якоря из вокала + интерполяция пропусков.

    Строко-центричная схема: каждая строка LRC обрабатывается в своём
    окне [start, end]. Метки строк — самый надёжный из имеющихся сигналов
    (пословное распознавание whisper на реальном пении регулярно путает
    слова соседних фраз, и «прижимание» пропущенных слов к соседним
    якорям уводило целые строки на чужое пение — проверено, до 11 с).

    Внутри строки:
      • якорные слова фиксируются по вокалу;
      • пропуски между якорями заполняются мини-выравниванием со
        свободными asr-словами того же промежутка (реальное пение,
        которое whisper расслышал иначе), остаток — по слогам;
      • строка без якорей целиком раскладывается в своём окне.
    Слова никогда не выходят за окно своей строки — song flow живёт
    по меткам LRC, а не по удачам распознавания.
    """
    out: list[list[float] | None] = [None] * len(flat)
    anchor_ids = {id(a) for a in anchors.values()}
    for i, a in anchors.items():
        out[i] = [a["start"], a["end"]]

    def spread(indices: list[int], t0: float, t1: float, mode: str = "spread") -> None:
        if not indices:
            return
        t0 = max(0.0, t0)
        t1 = max(t0 + 0.06 * len(indices), t1)
        weights = [_syllables(flat[i]["text"]) for i in indices]
        total_w = sum(weights)
        natural = total_w * ALIGN_SYLL_SEC
        if mode == "right" and natural < t1 - t0:
            t0 = t1 - natural  # прижать к концу (начало следующей фразы)
        elif mode == "left" and natural < t1 - t0:
            t1 = t0 + natural  # продлить от начала (хвост предыдущей фразы)
        t = t0
        for i, w in zip(indices, weights):
            d = max(0.06, (t1 - t0) * w / total_w)
            out[i] = [t, t + d]
            t += d

    def fill_window(indices: list[int], t0: float, t1: float) -> None:
        """Заполнить промежуток: мини-выравнивание со свободными asr-словами
        (это реальное пение, которое whisper расслышал иначе), остаток —
        раскладка по слогам. Всё строго внутри [t0, t1]."""
        if not indices:
            return
        t0 = max(0.0, t0)
        t1 = max(t0 + 0.06 * len(indices), min(t1, duration - 0.05) if duration > 0 else t1)
        free = [
            w for w in asr_words
            if id(w) not in anchor_ids
               and w["start"] >= t0 - 0.05 and w["end"] <= t1 + 0.05
        ]
        if free:
            mini = _align_nw(
                [flat[i]["text"] for i in indices],
                [w["text"] for w in free],
            )
            for gi, ai in mini:
                fi = indices[gi]
                w = free[ai]
                ws = max(t0, w["start"])
                we = min(t1, w["end"])
                if we > ws + 0.03:
                    out[fi] = [ws, we]
        rest = [i for i in indices if out[i] is None]
        if rest:
            spread(rest, t0, t1)

    # слова по строкам (в порядке строк)
    by_line: dict[int, list[int]] = {}
    for i, f in enumerate(flat):
        by_line.setdefault(f["li"], []).append(i)

    # якоря вне своих строк (за tolerance) уже отброшены в align_track;
    # «следующий якорь в целом» нужен только строкам без меток LRC
    all_anchor_starts = sorted(a["start"] for a in anchors.values())

    def next_anchor_after(t: float) -> float | None:
        for s in all_anchor_starts:
            if s > t + 0.02:
                return s - 0.02
        return None

    placed_end = 0.0  # конец последнего размещённого слова (для строк без меток)

    for li in sorted(by_line):
        idxs_line = by_line[li]
        ls = line_starts.get(li)
        le = line_ends.get(li)

        missing = [i for i in idxs_line if out[i] is None]
        if not missing:
            placed_end = max(placed_end, out[idxs_line[-1]][1])
            continue

        # границы окна строки
        if ls is not None:
            win_lo = ls
            win_hi = le if le is not None else ls + 2.0
        else:
            # строка без метки (редкий случай): от последнего размещённого
            # слова до следующего якоря где угодно в треке
            win_lo = placed_end + 0.02
            na = next_anchor_after(win_lo)
            win_hi = na if na is not None else (duration - 0.05 if duration > 0 else win_lo + 2.0)

        # фиксированные точки внутри строки: якорные слова
        # раны пропущенных слов между якорями заполняем в суженных окнах
        fixed = [i for i in idxs_line if out[i] is not None]
        runs: list[list[int]] = []
        cur: list[int] = []
        for i in idxs_line:
            if out[i] is None:
                cur.append(i)
            else:
                if cur:
                    runs.append(cur)
                    cur = []
        if cur:
            runs.append(cur)

        # окно строки может быть гигантским (инструментальный проигрыш,
        # автор LRC размечает «пустые» строки на 20+ с) — слова обязаны
        # сесть на реальное пение, а не расползаться по всему окну
        natural_line = sum(_syllables(flat[i]["text"]) for i in idxs_line) * ALIGN_SYLL_SEC
        if not fixed and win_hi - win_lo > max(natural_line * 2.0, 4.0) and vocals_path is not None:
            acts = _vocal_activity(vocals_path, win_lo, min(win_hi, win_lo + 60.0))
            if acts:
                # берём пение, начиная с метки строки (первое «слово»
                # поётся ближе к началу окна): раскладываем по слогам
                # внутри первого достаточно длинного участка пения
                need = max(natural_line, 0.5)
                best = None
                for a0, a1 in acts:
                    if a1 - a0 >= need * 0.6:
                        best = (a0, a1)
                        break
                if best is None:
                    best = max(acts, key=lambda s: s[1] - s[0])
                span = min(best[1], best[0] + need)
                win_lo, win_hi = best[0] - 0.02, max(span + 0.05, best[0] + need * 0.6)

        for run in runs:
            first, last = run[0], run[-1]
            pos_first = idxs_line.index(first)
            pos_last = idxs_line.index(last)
            # левая граница: конец предыдущего якоря строки или начало окна
            if pos_first > 0 and out[idxs_line[pos_first - 1]] is not None:
                lo = out[idxs_line[pos_first - 1]][1] + 0.02
            else:
                lo = win_lo
            # правая граница: начало следующего якоря строки или конец окна
            if pos_last < len(idxs_line) - 1 and out[idxs_line[pos_last + 1]] is not None:
                hi = out[idxs_line[pos_last + 1]][0] - 0.02
            else:
                hi = win_hi

            # ран не должен расползаться по инструментальному проигрышу:
            # если доступный промежуток много длиннее естественной длины
            # слов рана — прижимаем раскладку к реальному пению (RMS-актив)
            natural_run = sum(_syllables(flat[i]["text"]) for i in run) * ALIGN_SYLL_SEC
            span = hi - lo
            if (
                    vocals_path is not None
                    and span > max(natural_run * 2.0, 3.0)
            ):
                acts = _vocal_activity(vocals_path, lo, min(hi, lo + 60.0))
                if acts:
                    need = max(natural_run, 0.4)
                    best = None
                    for a0, a1 in acts:
                        if a1 - a0 >= need * 0.5:
                            best = (a0, min(a1, a0 + need))
                            break
                    if best is None:
                        a0, a1 = max(acts, key=lambda s: s[1] - s[0])
                        best = (a0, min(a1, a0 + need))
                    lo = best[0]
                    hi = max(best[1], lo + need * 0.5)

            fill_window(run, max(lo, win_lo), min(hi, win_hi))

        # строка без единого якоря: единый рун от win_lo до win_hi
        # (покрыт общим циклом ранов выше: fixed пуст, один рун на всю строку)

        for i in idxs_line:
            if out[i] is not None:
                placed_end = max(placed_end, out[i][1])

    # страховка: всё, что осталось незаполненным (не должно случаться) —
    # между соседями в общем порядке
    leftover = [i for i in range(len(flat)) if out[i] is None]
    for i in leftover:
        prev_end = out[i - 1][1] if i > 0 and out[i - 1] is not None else 0.0
        nxt = None
        for j in range(i + 1, len(flat)):
            if out[j] is not None:
                nxt = out[j][0]
                break
        t1 = nxt - 0.02 if nxt is not None else (duration - 0.05 if duration > 0 else prev_end + 2.0)
        out[i] = [prev_end + 0.02, max(prev_end + 0.08, min(t1, prev_end + 0.5))]

    return out


def align_track(track_dir: Path) -> int:
    """pipeline.py align <trackId> — пословное выравнивание текста по вокалу."""
    started = time.time()
    try:
        lyrics_file = track_dir / "lyrics.json"
        vocals_file = track_dir / "vocals.wav"
        if not lyrics_file.exists():
            write_align_status(track_dir, "failed", 0, "Текст песни не передан")
            write_alignment(track_dir, {"ok": False, "reason": "no-lyrics"})
            return 1
        if not vocals_file.exists():
            write_align_status(track_dir, "failed", 0, "Вокальная дорожка не найдена")
            write_alignment(track_dir, {"ok": False, "reason": "no-vocals"})
            return 1

        lyrics = json.loads(lyrics_file.read_text(encoding="utf-8"))
        lines = [l for l in (lyrics.get("lines") or []) if str(l.get("text", "")).strip()]
        if not lines:
            write_align_status(track_dir, "failed", 0, "Текст песни пуст")
            write_alignment(track_dir, {"ok": False, "reason": "no-lyrics"})
            return 1

        # плоский список слов текста (нормализованный + оригинал).
        # Токены без букв («—», «...») тоже считаем — они не становятся
        # якорями, но обязаны присутствовать, чтобы количество слов совпало
        # с разбиением на клиенте.
        flat: list[dict] = []
        for li, line in enumerate(lines):
            for token in str(line["text"]).split():
                norm = _norm_word(token)
                flat.append({"li": li, "text": norm, "orig": token[:80]})
        if not flat:
            write_align_status(track_dir, "failed", 0, "Текст песни пуст")
            write_alignment(track_dir, {"ok": False, "reason": "no-lyrics"})
            return 1

        if sf is None:
            # soundfile недоступен (например, не вшит в PyInstaller-сборку) —
            # это НЕ повод падать: если у строк есть LRC-метки, раскладываем
            # слова по ним; без меток честно сообщаем, что нужен soundfile.
            starts = [float(l.get("start", 0) or 0) for l in lines]
            ends = [float(l.get("end", 0) or 0) for l in lines]
            n_distinct = len(set(round(s, 2) for s in starts))
            timed = sum(1 for s in starts if s > 0.05)
            if n_distinct >= max(3, len(lines) // 3) and timed >= len(lines) * 0.5:
                result_lines = []
                for li, line in enumerate(lines):
                    s0 = starts[li]
                    e0 = ends[li] if ends[li] > s0 else s0 + 1.0
                    tokens = str(line.get("text", "")).split()
                    ws = _spread_tokens(tokens, s0, e0)
                    result_lines.append({
                        "index": li,
                        "text": str(line.get("text", ""))[:300],
                        "start": round(s0, 3),
                        "end": round(e0, 3),
                        "words": ws,
                    })
                write_alignment(track_dir, {
                    "ok": True,
                    "engine": "lrc-only",
                    "pipelineVersion": PIPELINE_VERSION,
                    "mode": "lrc",
                    "language": None,
                    "coverage": 0.0,
                    "matched": 0,
                    "total": len(flat),
                    "durationSec": 0.0,
                    "elapsedSec": round(time.time() - started, 1),
                    "createdAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "warning": "Пакет soundfile недоступен в этой сборке: "
                               "слова разложены по меткам строк LRC",
                    "lines": result_lines,
                })
                write_align_status(
                    track_dir, "done", 1.0,
                    f"[{PIPELINE_VERSION}] Готово по меткам LRC "
                    f"({len(flat)} слов) — soundfile недоступен",
                )
                return 0
            write_align_status(track_dir, "failed", 0, "В этой сборке нет пакета soundfile")
            write_alignment(track_dir, {"ok": False, "reason": "no-soundfile"})
            return 1

        duration = 0.0
        try:
            duration = float(sf.info(str(vocals_file)).duration)
        except Exception:  # noqa: BLE001 — длительность не критична
            duration = 0.0

        write_align_status(track_dir, "running", 0.08, "Готовим выравнивание")
        # НИКАКОЙ СБОЙ РАСПОЗНАВАНИЯ НЕ ДОЛЖЕН ПАДАТЬ ОШИБКОЙ: модель может
        # не загрузиться (huggingface.co недоступен — при этом lrclib.net
        # может работать), whisper может не быть установлен и т.д. Раньше
        # исключение улетало в общий except → «Выравнивание не удалось» →
        # клиент растягивал строки равномерно. Теперь — фолбэк на фразы
        # пения (words=[] → режим phrases-only) с честным пояснением.
        words: list[dict] = []
        language: str | None = None
        try:
            words, language = _whisper_words(vocals_file, lines, duration, track_dir)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            write_align_status(
                track_dir, "running", 0.1,
                "Распознавание вокала недоступно "
                f"({str(e)[:120]}) — раскладываем строки по фразам пения",
            )

        # --- валидация меток строк LRC -------------------------------------
        # Меткам можно верить, только если они «настоящие»: строгий LRC из
        # базы с реальными временами. Plain-текст из редактора приходит с
        # start=0 у всех строк (или почти одинаковых) — тогда метки НЕ
        # используются вовсе, строки раскладывает реальный вокал (фразы
        # пения). Иначе окна [0..0] отбрасывали все якоря whisper и
        # выравнивание падало «Вокал распознан плохо» — проверено.
        starts_raw = [float(l.get("start", 0) or 0) for l in lines]
        n_distinct = len(set(round(s, 2) for s in starts_raw))
        timed = sum(1 for s in starts_raw if s > 0.05)
        has_lrc = n_distinct >= max(3, len(lines) // 3) and (
                timed >= len(lines) * 0.5 or (len(lines) > 2 and starts_raw[0] < 0.05 and timed >= 1)
        )

        # --- сопоставление слов текста с распознанным вокалом ---------------
        # Двухстадийно: сначала строки грубо привязываются к реальному
        # пению (фразы вокала + якоря первого прохода), затем слова
        # сопоставляются NW внутри своих строк. Прямое глобальное NW
        # «без окон» пробовали: whisper-мусор в проигрышах притягивал
        # начало текста к случайным местам (строка 0 улетала на 11 с),
        # а строки без якорей прыгали по фразам вне порядка.
        flat_texts = [f["text"] for f in flat]
        asr_times = [(w["start"], w["end"]) for w in words]

        # проход 1: грубые якоря (без окон — просто найти, где что поётся)
        pairs0 = _align_nw(flat_texts, [w["text"] for w in words])
        rough_anchors: dict[int, dict] = {}
        for fi, wi in pairs0:
            natural = _syllables(flat[fi]["text"]) * ALIGN_SYLL_SEC + 0.25
            anchor = words[wi]
            dur = anchor["end"] - anchor["start"]
            if dur > natural * 1.6:
                a0 = anchor["start"]
                a1 = min(anchor["end"], a0 + max(natural, 0.4))
                anchor = {"text": anchor["text"], "start": a0, "end": max(a1, a0 + 0.1)}
            rough_anchors[fi] = anchor

        # проход 2: окна строк. С валидным LRC — из меток; иначе —
        # последовательная раскладка строк по фразам пения (вокал ведёт)
        if has_lrc:
            line_win_by_line: list[tuple[float, float]] = []
            for line in lines:
                ls = float(line.get("start", 0) or 0)
                le = float(line.get("end", ls + 2.0) or 0)
                line_win_by_line.append((ls, max(le, ls + 0.4)))
            interp_mode = "lrc"
        else:
            phrases = _vocal_phrases(vocals_file)
            span = _assign_lines_to_phrases(flat, rough_anchors, phrases, duration)
            line_win_by_line = [(span[li][0], span[li][1]) for li in range(len(lines))]
            interp_mode = "vocals"
        word_win: list[tuple[float, float]] = [
            line_win_by_line[f["li"]] for f in flat
        ]

        # проход 3: NW внутри окон строк — финальные якоря
        pairs = _align_nw(flat_texts, [w["text"] for w in words], word_win, asr_times)
        anchors: dict[int, dict] = {}
        for fi, wi in pairs:
            anchor = words[wi]
            # якорь обязан попадать в окно своей строки (± tolerance):
            # whisper путает слова соседних строк, и без проверки строки
            # уезжают на чужое место. Для окон «из фраз» tolerance меньше —
            # фраза и так реальное пение, далеко от неё быть не может
            ls, le = word_win[fi]
            tol = ALIGN_LINE_TOLERANCE if interp_mode == "lrc" else 1.25
            mid = (anchor["start"] + anchor["end"]) / 2.0
            if mid < ls - tol or mid > le + tol:
                continue
            natural = _syllables(flat[fi]["text"]) * ALIGN_SYLL_SEC + 0.25
            dur = anchor["end"] - anchor["start"]
            if dur > natural * 1.6:
                a0 = anchor["start"]
                a1 = min(anchor["end"], a0 + max(natural, 0.4))
                anchor = {"text": anchor["text"], "start": a0, "end": max(a1, a0 + 0.1)}
            anchors[fi] = anchor

        total = len(flat)
        matched = len(anchors)
        coverage = matched / total if total else 0.0

        # НИЗКОЕ ПОКРЫТИЕ БОЛЬШЕ НЕ ОШИБКА: раньше ошибка «Вокал распознан
        # плохо» откатывала клиент на равномерную растяжку строк по всей
        # песне — то, на что жаловались («строки как будто равномерно
        # растянуты»). Теперь всегда отдаём лучший результат, который
        # смогли построить; качество отражаем в сообщении.
        if words:
            line_starts_map = {li: line_win_by_line[li][0] for li in range(len(lines))}
            line_ends_map = {li: line_win_by_line[li][1] for li in range(len(lines))}
            out = _interpolate_words(
                flat, anchors, words, duration, line_starts_map, line_ends_map,
                vocals_file,
            )
        else:
            # whisper недоступен (нет модели/сети) — раскладка по фразам
            # пения: строки последовательно занимают реальные фразы вокала
            interp_mode = "phrases-only"
            phrases = _vocal_phrases(vocals_file)
            span = _assign_lines_to_phrases(flat, {}, phrases, duration)
            out = [None] * len(flat)
            for i, f in enumerate(flat):
                lo, hi = span.get(f["li"], (0.0, 2.0))
                w_count = sum(1 for x in flat if x["li"] == f["li"])
                pos = sum(1 for x in flat[:i] if x["li"] == f["li"])
                dur = max(0.06, (hi - lo) / max(1, w_count))
                out[i] = [lo + pos * dur, lo + (pos + 1) * dur]

        # страховка монотонности
        prev_end = -1.0
        for i, tw in enumerate(out):
            if tw is None:
                continue  # не должно случиться, но на всякий случай
            if tw[0] < prev_end:
                tw[0] = prev_end
            if tw[1] < tw[0] + 0.06:
                tw[1] = tw[0] + 0.06
            prev_end = tw[1]

        # сборка строк
        by_line: dict[int, list[dict]] = {}
        for i, f in enumerate(flat):
            tw = out[i] or [lines[f["li"]].get("start", 0.0), (lines[f["li"]].get("start", 0.0)) + 0.4]
            by_line.setdefault(f["li"], []).append({
                "text": f["orig"],
                "start": round(tw[0], 3),
                "end": round(tw[1], 3),
            })

        result_lines = []
        for li, line in enumerate(lines):
            ws = by_line.get(li, [])
            if ws:
                start = ws[0]["start"]
                end = ws[-1]["end"] + 0.15
            else:
                # строка без слов (не должно случаться) — интерполированное окно
                s0 = line_starts_map.get(li, 0.0)
                start, end = s0, s0 + 1.0
            result_lines.append({
                "index": li,
                "text": str(line.get("text", ""))[:300],
                "start": round(start, 3),
                "end": round(max(start + 0.4, end), 3),
                "words": ws,
            })

        # предупреждение о качестве — НЕ ошибка: клиент продолжит работу
        # с этим результатом вместо равномерной растяжки
        if interp_mode == "phrases-only":
            quality_note = "Распознавание недоступно: строки разложены по фразам вокала"
        elif coverage < ALIGN_MIN_COVERAGE:
            quality_note = (
                f"Вокал распознан частично ({matched} из {total} слов), "
                "строки дополнительно разложены по фразам вокала"
            )
        elif interp_mode == "vocals":
            quality_note = "Метки строк не использованы: строки разложены по фразам вокала"
        else:
            quality_note = None

        write_alignment(track_dir, {
            "ok": True,
            "engine": "whisper" if words else "phrases",
            "pipelineVersion": PIPELINE_VERSION,
            "model": os.environ.get("KARAOKE_WHISPER_MODEL", "base") if words else None,
            "mode": interp_mode,
            "language": language,
            "coverage": round(coverage, 3),
            "matched": matched,
            "total": total,
            "durationSec": round(duration, 3),
            "elapsedSec": round(time.time() - started, 1),
            "createdAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "warning": quality_note,
            "lines": result_lines,
        })
        msg = f"[{PIPELINE_VERSION}] Готово: {matched} из {total} слов привязаны к вокалу"
        if quality_note:
            msg += f". {quality_note}"
        write_align_status(track_dir, "done", 1.0, msg)
        return 0

    except Exception as e:  # noqa: BLE001
        traceback.print_exc(file=sys.stderr)
        write_align_status(track_dir, "failed", 0, f"Выравнивание не удалось: {e}"[:300])
        write_alignment(track_dir, {"ok": False, "reason": "error", "error": f"{e}"[:300]})
        return 1


def main() -> int:
    args = sys.argv[1:]
    if args and args[0] == "align":
        # pipeline.py align <trackId> — пословное выравнивание текста по вокалу
        if len(args) < 2:
            print("usage: pipeline.py align <trackId>", file=sys.stderr)
            return 2
        return align_track(Path.cwd())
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
