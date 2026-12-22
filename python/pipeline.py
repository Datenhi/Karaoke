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

ALIGN_MIN_COVERAGE = 0.30   # ниже — считаем выравнивание неудачным
ALIGN_SIM_MIN = 0.55         # порог похожести слова для «якоря»
ALIGN_GAP_PENALTY = 0.35     # штраф NW за пропуск слова
ALIGN_MAX_WORD_SEC = 2.5     # whispers иногда даёт абсурдные длительности
ALIGN_SYLL_SEC = 0.45        # оценка «секунд на слог» для интерполяции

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


def _align_nw(a: list[str], b: list[str]) -> list[tuple[int, int]]:
    """Needleman–Wunsch: пары индексов (текст, вокал) похожих слов.
    Монотонность по обеим последовательностям гарантирует правильный порядок."""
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
        flat: list[dict], anchors: dict[int, dict], asr_words: list[dict], duration: float
) -> list[list[float] | None]:
    """Тайминги всех слов: якоря из вокала + интерполяция пропусков.

    Пропущенные слова не раскидываем равномерно по паузе (получается
    «подсветка на рандоме»), а:
      • прижимаем к соседней пропетой фразе (правое выравнивание к
        следующему якорю — слова обычно начинают следующую фразу);
      • хвост предыдущей строки продлеваем от её последнего якоря;
      • свободные (не ставшие якорями) слова распознавания внутри
        промежутка — это реальное пение, которое whisper расслышал
        иначе: сверяем с ними ещё раз мини-выравниванием.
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

    idxs = sorted(anchors.keys())

    # слова до первого якоря — прижимаем к первой пропетой фразе
    head = list(range(0, idxs[0])) if idxs else []
    if head:
        t1 = max(0.0, anchors[idxs[0]]["start"] - 0.02)
        spread(head, 0.0, t1, "right")

    # слова после последнего якоря — от последней фразы вперёд
    tail = list(range(idxs[-1] + 1, len(flat))) if idxs else []
    if tail:
        t0 = anchors[idxs[-1]]["end"] + 0.02
        t1 = duration - 0.05 if duration > t0 + 0.1 else t0 + len(tail) * ALIGN_SYLL_SEC
        spread(tail, t0, t1)

    # промежутки между якорями
    for k in range(len(idxs) - 1):
        i0, i1 = idxs[k], idxs[k + 1]
        gap = list(range(i0 + 1, i1))
        if not gap:
            continue
        ta, tb = anchors[i0], anchors[i1]
        t0 = ta["end"] + 0.02
        t1 = max(t0 + 0.06 * len(gap), tb["start"] - 0.02)

        # свободные asr-слова внутри промежутка — реальное пение
        free = [
            w for w in asr_words
            if id(w) not in anchor_ids
               and w["start"] >= ta["end"] - 0.02
               and w["end"] <= tb["start"] + 0.02
        ]
        if free:
            mini = _align_nw([flat[i]["text"] for i in gap], [w["text"] for w in free])
            mini_map = {gap[gi]: free[ai] for gi, ai in mini}
            for fi, w in mini_map.items():
                out[fi] = [w["start"], w["end"]]
            # раскладываем оставшиеся слова между мини-якорями
            left = t0
            run: list[int] = []
            for fi in gap:
                if fi in mini_map:
                    spread(run, left + 0.02, mini_map[fi]["start"] - 0.02)
                    run = []
                    left = mini_map[fi]["end"]
                else:
                    run.append(fi)
            # последний рун — прижимаем к следующей фразе (не расползаемся по тишине)
            if run:
                spread(run, left + 0.02, t1, "right")
        else:
            # в промежутке тишина: слова следующей строки прижимаем к
            # следующему якорю, хвост предыдущей — продлеваем от якоря
            line_b = flat[i1]["li"]
            right_part = [i for i in gap if flat[i]["li"] >= line_b]
            left_part = [i for i in gap if flat[i]["li"] < line_b]
            if right_part and left_part:
                spread(left_part, t0, t1, "left")
                spread(right_part, t0, t1, "right")
            elif right_part:
                spread(right_part, t0, t1, "right")
            else:
                spread(left_part, t0, t1, "left")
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

        if sf is None:
            raise RuntimeError("не установлен пакет soundfile")

        duration = 0.0
        try:
            duration = float(sf.info(str(vocals_file)).duration)
        except Exception:  # noqa: BLE001 — длительность не критична
            duration = 0.0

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

        write_align_status(track_dir, "running", 0.08, "Готовим выравнивание")
        words, language = _whisper_words(vocals_file, lines, duration, track_dir)

        write_align_status(track_dir, "running", 0.85, "Привязываем слова текста к вокалу")
        pairs = _align_nw([f["text"] for f in flat], [w["text"] for w in words])
        anchors: dict[int, dict] = {}
        for fi, wi in pairs:
            anchors[fi] = words[wi]

        total = len(flat)
        matched = len(anchors)
        coverage = matched / total if total else 0.0

        if matched == 0 or coverage < ALIGN_MIN_COVERAGE:
            write_align_status(
                track_dir, "failed", 1.0,
                f"Вокал распознан плохо ({matched}/{total} слов) — "
                "используем разметку по контуру мелодии",
            )
            write_alignment(track_dir, {
                "ok": False,
                "reason": "low-coverage",
                "coverage": round(coverage, 3),
                "matched": matched,
                "total": total,
                "language": language,
            })
            return 1

        out = _interpolate_words(flat, anchors, words, duration)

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
            lrc_start = float(line.get("start", 0) or 0)
            next_start = None
            if li + 1 < len(lines):
                next_start = float(lines[li + 1].get("start", 0) or 0)
            if ws:
                start = ws[0]["start"]
                end = ws[-1]["end"] + 0.15
                if next_start is not None:
                    end = min(end, max(start + 0.4, next_start - 0.05))
            else:
                # строка без слов (не должно случаться) — метка LRC
                start, end = lrc_start, lrc_start + 1.0
            result_lines.append({
                "index": li,
                "text": str(line.get("text", ""))[:300],
                "start": round(start, 3),
                "end": round(max(start + 0.4, end), 3),
                "words": ws,
            })

        write_alignment(track_dir, {
            "ok": True,
            "engine": "whisper",
            "model": os.environ.get("KARAOKE_WHISPER_MODEL", "base"),
            "language": language,
            "coverage": round(coverage, 3),
            "matched": matched,
            "total": total,
            "durationSec": round(duration, 3),
            "elapsedSec": round(time.time() - started, 1),
            "createdAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "lines": result_lines,
        })
        write_align_status(
            track_dir, "done", 1.0,
            f"Готово: {matched} из {total} слов привязаны к вокалу",
        )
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