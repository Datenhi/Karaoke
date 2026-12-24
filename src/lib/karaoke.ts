import type { PitchContour } from "./types";
import { freqToMidi } from "./types";

/** Записанный кадр пользователя: время и нота (null — не спел/пауза) */
export interface UserFrame {
    t: number;
    midi: number | null;
}

/**
 * Октаво-нечувствительное расстояние между нотами в полутонах.
 * Мужчина и женщина могут петь в разных октавах — это не должно снижать оценку.
 */
export function octaveInsensitiveDistance(a: number, b: number): number {
    let d = Math.abs(a - b) % 12;
    if (d > 6) d = 12 - d;
    return d;
}

/** Индекс ближайшего к времени t кадра контура (бинарный поиск) */
export function contourIndex(contour: PitchContour, t: number): number {
    const { t: times } = contour;
    let lo = 0;
    let hi = times.length - 1;
    if (times.length === 0) return -1;
    if (t <= times[0]) return 0;
    if (t >= times[hi]) return hi;
    while (lo < hi - 1) {
        const mid = (lo + hi) >> 1;
        if (times[mid] <= t) lo = mid;
        else hi = mid;
    }
    return lo;
}

/** Медианный midi в диапазоне [t0, t1] или null */
export function medianMidiInRange(contour: PitchContour, t0: number, t1: number): number | null {
    const i0 = contourIndex(contour, t0);
    const i1 = contourIndex(contour, t1);
    if (i0 < 0 || i1 < i0) return null;
    const vals: number[] = [];
    for (let i = i0; i <= i1 && i < contour.t.length; i++) {
        if (contour.t[i] >= t0 - 0.02 && contour.t[i] <= t1 + 0.02) vals.push(contour.midi[i]);
    }
    if (vals.length === 0) return null;
    vals.sort((a, b) => a - b);
    return vals[vals.length >> 1];
}

export interface WordEvaluation {
    score: number; // 0..100
    kind: "perfect" | "good" | "ok" | "bad" | "missed" | "free";
}

/**
 * Оценка спетого слова.
 * refMidi — медианная нота оригинала в этом слове (null — в оригинале инструментал).
 * userFrames — кадры пользователя за время слова (± небольшие поля).
 */
export function evaluateWord(refMidi: number | null, userFrames: UserFrame[], _windowSec?: number): WordEvaluation {
    const voiced = userFrames.filter((f): f is { t: number; midi: number } => f.midi !== null);
    const voicedRatio = voiced.length / Math.max(1, userFrames.length);

    if (refMidi === null) {
        // опорной мелодии нет (в оригинале здесь инструментал): учитываем только участие
        if (voicedRatio > 0.25) return { score: 80, kind: "free" };
        return { score: 60, kind: "free" };
    }
    if (voiced.length < 2 || voicedRatio < 0.15) {
        return { score: 0, kind: "missed" };
    }
    const userMedian = median(voiced.map((v) => v.midi));
    const dist = octaveInsensitiveDistance(userMedian, refMidi);

    // 60% — точность ноты, 40% — ритм (доля спетого времени)
    const pitchScore = Math.max(0, 100 - dist * 45);
    const rhythmScore = Math.min(100, Math.round((voicedRatio / 0.7) * 100));
    const score = Math.round(pitchScore * 0.6 + rhythmScore * 0.4);

    if (dist <= 0.7 && voicedRatio >= 0.5) return { score: Math.max(score, 92), kind: "perfect" };
    if (dist <= 1.3) return { score: Math.max(score, 75), kind: "good" };
    if (dist <= 2.5) return { score, kind: "ok" };
    return { score: Math.min(score, 45), kind: "bad" };
}

export function median(vals: number[]): number {
    if (vals.length === 0) return 0;
    const s = [...vals].sort((a, b) => a - b);
    return s[s.length >> 1];
}

/** Сегменты контура для пиано-ролла: склейные кадры близких нот */
export interface ContourSegment {
    midi: number;
    start: number;
    end: number;
}

export function buildSegments(contour: PitchContour, t0: number, t1: number, maxSeg = 400): ContourSegment[] {
    const segs: ContourSegment[] = [];
    const i0 = Math.max(0, contourIndex(contour, t0 - 1));
    const i1 = Math.min(contour.t.length - 1, contourIndex(contour, t1 + 1));

    // 0) Отбрасываем ноты вне диапазона певческого голоса (E3..C6):
    //    YIN даёт суб-октавные выбросы на паузах и басовом аккомпанементе
    //    (ниже E3 = midi 52 на реальном треке давал 30 % точек — «бит»).
    const LO_VOICE = 52;
    const HI_VOICE = 84;
    const tV: number[] = [];
    const mV: number[] = [];
    for (let i = i0; i <= i1; i++) {
        const t = contour.t[i];
        if (t < t0 - 1 || t > t1 + 1) continue;
        const m = contour.midi[i];
        if (m < LO_VOICE || m > HI_VOICE) continue;
        tV.push(t);
        mV.push(m);
    }

    // 1) Медианное сглаживание (~0.4 с): YIN дрожит на тремоло/вибрато вокала,
    //    из-за чего сплошная нота распадается в «пунктир» блоков.
    const half = 8;
    const sm: number[] = [];
    for (let i = 0; i < mV.length; i++) {
        const a = Math.max(0, i - half);
        const b = Math.min(mV.length - 1, i + half);
        const win = mV.slice(a, b + 1).sort((x, y) => x - y);
        sm.push(win[win.length >> 1]);
    }

    // 2) Склейка кадров в сегменты по сглаженным значениям
    let cur: ContourSegment | null = null;
    const raw: ContourSegment[] = [];
    const hop = contour.hop;
    for (let i = 0; i < sm.length; i++) {
        const t = tV[i];
        const m = sm[i];
        if (cur && Math.abs(m - cur.midi) <= 0.75 && t - cur.end <= hop * 2.5) {
            cur.end = t;
        } else {
            cur = { midi: m, start: t, end: t };
            raw.push(cur);
        }
    }

    // 3) Анти-«фантомные ноты»: одиночные YIN-пики (остатки бита/баса в
    //    вокальной дорожке) живут 1–2 кадра. Нота короче 0.09 с — не нота:
    //    такие сегменты не рисуем на пиано-ролле. Доля мусора на реальном
    //    треке — 96 % всех сегментов; после фильтра россыпи исчезают,
    //    настоящее пение (даже короткие ноты ≥ 0.1 с) остаётся.
    const MIN_NOTE = 0.09;
    for (const s of raw) {
        if (s.end - s.start >= MIN_NOTE || tV.length <= 2) segs.push(s);
    }
    return segs.slice(0, maxSeg);
}

/** Нота пользователя, приведённая к диапазону отображения (для пиано-ролла) */
export function foldToRange(midi: number, lo: number, hi: number): number {
    let m = midi;
    while (m < lo && m + 12 <= hi) m += 12;
    while (m > hi && m - 12 >= lo) m -= 12;
    return m;
}

export { freqToMidi };