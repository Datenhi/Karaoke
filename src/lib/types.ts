export type TrackStatus = "processing" | "ready" | "failed";

/** Слово караоке с таймингами заливки */
export interface KaraokeWord {
    text: string;
    start: number;
    end: number;
}

/** Строка караоке: текст + окно времени + слова */
export interface KaraokeLine {
    text: string;
    start: number;
    end: number;
    words: KaraokeWord[];
}

/** Текст песни целиком (после LRC или редактора синхронизации) */
export interface LyricsData {
    source: "lrc" | "editor" | "word-lrc" | "online";
    lines: KaraokeLine[];
}

export interface LyricsHit {
    id: number;
    trackName: string;
    artistName: string;
    albumName: string | null;
    duration: number | null;
    syncedLyrics: string;
}

/** Опорная мелодия вокала (результат YIN-анализа на сервере) */
export interface PitchContour {
    t: number[];
    midi: number[];
    hop: number;
}

/** Строка пословного выравнивания текста по вокалу (alignment.json) */
export interface AlignedLine {
    index: number;
    text: string;
    start: number;
    end: number;
    words: KaraokeWord[];
}

/** Итог пословного выравнивания (pipeline.py align) */
export interface WordAlignment {
    ok: boolean;
    engine?: string;
    model?: string;
    language?: string | null;
    coverage?: number;
    matched?: number;
    total?: number;
    reason?: string;
    error?: string;
    lines?: AlignedLine[];
}

/** Ответ GET /api/tracks/:id/align */
export interface AlignState {
    state: "none" | "running" | "ready" | "failed";
    message?: string;
    progress?: number;
    alignment?: WordAlignment | null;
}

/** Прогресс серверного пайплайна обработки трека */
export interface PipelineStatus {
    stage: "queue" | "separation" | "pitch" | "encode" | "done";
    progress: number;
    message?: string;
}

/** Запись в таблице результатов */
export interface ScoreEntry {
    id: string;
    player: string;
    score: number;
    accuracy: number;
    maxCombo: number;
    createdAt: string;
}

/** Карточка трека для клиента */
export interface TrackDetail {
    id: string;
    title: string;
    artist: string;
    status: TrackStatus;
    error: string | null;
    mode: "ai" | "dsp" | null;
    warning: string | null;
    durationSec: number | null;
    hasLyrics: boolean;
    createdAt: string;
    bestScore: number | null;
    playsCount: number;
    lyrics: LyricsData | null;
    scores: ScoreEntry[];
    pipeline: PipelineStatus | null;
}

const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

/** MIDI-нота (может быть дробной) в имя вида «C4» / «F#4» */
export function midiToNoteName(midi: number): string {
    const n = Math.round(midi);
    const cents = Math.round((midi - n) * 100);
    const name = `${NOTE_NAMES[((n % 12) + 12) % 12]}${Math.floor(n / 12) - 1}`;
    return cents === 0 ? name : `${name}${cents > 0 ? "+" : ""}${cents}`;
}

/** Частота (Гц) в MIDI-ноту (69 = A4 = 440 Гц) */
export function freqToMidi(freq: number): number {
    return 69 + 12 * Math.log2(freq / 440);
}