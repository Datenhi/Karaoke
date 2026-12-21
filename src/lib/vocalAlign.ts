import type { KaraokeLine, KaraokeWord, PitchContour } from "./types";
import { distributeWords, syllables } from "./timing";

/** Диапазон певческого голоса E2..C6 (как в пиано-ролле) — режем утечки аккомпанемента */
const VOICE_LO = 40;
const VOICE_HI = 84;

/** Максимальный систематический сдвиг текста, который пробуем скомпенсировать (с) */
const MAX_GLOBAL_SHIFT = 3;
/** Окно поиска начала вокальной фразы для прижатия начала строки (с) */
const SNAP_WINDOW = 1.6;

export interface VoicedSegment {
    start: number;
    end: number;
}

/** Кадры контура (только озвученные) → непрерывные отрезки пения */
export function buildVoicedSegments(contour: PitchContour, mergeGap = 0.13, minLen = 0.07): VoicedSegment[] {
    const { t, midi, hop } = contour;
    const segs: VoicedSegment[] = [];
    let cur: VoicedSegment | null = null;
    for (let i = 0; i < t.length; i++) {
        const m = midi[i];
        if (m < VOICE_LO || m > VOICE_HI) continue;
        const tt = t[i];
        if (cur && tt - cur.end <= mergeGap) {
            cur.end = tt + hop;
        } else {
            if (cur && cur.end - cur.start >= minLen) segs.push(cur);
            cur = { start: tt, end: tt + hop };
        }
    }
    if (cur && cur.end - cur.start >= minLen) segs.push(cur);
    return segs;
}

/** Ближайшее начало вокальной фразы к моменту t (не дальше snap) или null */
function nearestOnset(onsets: number[], t: number, snap: number): number | null {
    if (onsets.length === 0) return null;
    let lo = 0;
    let hi = onsets.length - 1;
    while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (onsets[mid] < t) lo = mid + 1;
        else hi = mid;
    }
    let best = onsets[lo];
    if (lo > 0 && Math.abs(onsets[lo - 1] - t) < Math.abs(best - t)) best = onsets[lo - 1];
    return Math.abs(best - t) <= snap ? best : null;
}

/**
 * Систематический сдвиг текста относительно вокала (в секундах, прибавляется к меткам).
 * Непрерывная оценка: насколько точно начала строк попадают в начала вокальных
 * фраз при разном сдвиге. Точное совпадение даёт полный балл, промах дальше 1.5 с — ноль.
 */
export function estimateGlobalOffset(lineStarts: number[], onsets: number[]): number {
    if (onsets.length === 0 || lineStarts.length < 4) return 0;

    const score = (delta: number): number => {
        let s = 0;
        for (const ls of lineStarts) {
            const t = ls + delta;
            let lo = 0;
            let hi = onsets.length - 1;
            while (lo < hi) {
                const mid = (lo + hi) >> 1;
                if (onsets[mid] < t) lo = mid + 1;
                else hi = mid;
            }
            let d = Math.abs(onsets[lo] - t);
            if (lo > 0) d = Math.min(d, Math.abs(onsets[lo - 1] - t));
            if (d < 1.5) s += 1 - d / 1.5;
        }
        return s;
    };

    const base = score(0);
    let best = 0;
    let bestScore = base;
    for (let d10 = -MAX_GLOBAL_SHIFT * 10; d10 <= MAX_GLOBAL_SHIFT * 10; d10++) {
        if (d10 === 0) continue;
        const sc = score(d10 / 10);
        if (sc > bestScore) {
            bestScore = sc;
            best = d10 / 10;
        }
    }
    const need = Math.max(1, Math.ceil(lineStarts.length * 0.1));
    return bestScore - base >= need ? best : 0;
}

/** Отрезки пения, пересекающиеся с окном [a, b) */
function clipSegs(segs: VoicedSegment[], a: number, b: number): VoicedSegment[] {
    const out: VoicedSegment[] = [];
    for (const s of segs) {
        if (s.start >= b) break;
        if (s.end <= a) continue;
        out.push({ start: Math.max(s.start, a), end: Math.min(s.end, b) });
    }
    return out;
}

/**
 * Перестроить тайминги строк и слов по реальному вокалу.
 * Текст не меняется, только start/end. Если вокала нет (контур пуст) —
 * строки возвращаются как есть.
 */
export function alignLinesToVocals(lines: KaraokeLine[], contour: PitchContour): KaraokeLine[] {
    if (lines.length === 0) return lines;
    const segs = buildVoicedSegments(contour);
    if (segs.length === 0) return lines;
    const onsets = segs.map((s) => s.start);

    const shift = estimateGlobalOffset(lines.map((l) => l.start), onsets);

    const starts: number[] = [];
    let prev = -Infinity;
    for (let i = 0; i < lines.length; i++) {
        let s = Math.max(0, lines[i].start + shift);
        const o = nearestOnset(onsets, s, SNAP_WINDOW);
        if (o !== null && o >= prev) s = o;
        if (s < prev + 0.05) s = prev + 0.05;
        starts.push(s);
        prev = s;
    }

    const out: KaraokeLine[] = [];
    for (let i = 0; i < lines.length; i++) {
        const src = lines[i];
        const a = starts[i];
        const rawDur = Math.max(0.4, src.end - src.start);
        const b =
            i + 1 < lines.length
                ? Math.max(a + 0.4, starts[i + 1] - 0.08)
                : a + Math.min(Math.max(rawDur, 2), 10);

        const toks = src.text.split(/\s+/).filter(Boolean);
        if (toks.length === 0) {
            out.push({ ...src, start: a, end: b, words: [] });
            continue;
        }

        const ivs = clipSegs(segs, a, b);
        const voiced = ivs.reduce((acc, s) => acc + (s.end - s.start), 0);

        if (voiced < 0.3) {
            out.push({ ...src, start: a, end: b, words: distributeWords(src.text, a, b) });
            continue;
        }

        const weights = toks.map(syllables);
        const totalW = weights.reduce((x, y) => x + y, 0);

        const timeAt = (p: number, preferNext: boolean): number => {
            let acc = 0;
            for (let k = 0; k < ivs.length; k++) {
                const len = ivs[k].end - ivs[k].start;
                if (p < acc + len - 1e-6) return ivs[k].start + (p - acc);
                if (Math.abs(p - (acc + len)) <= 1e-6) {
                    if (preferNext && k + 1 < ivs.length) return ivs[k + 1].start;
                    return ivs[k].end;
                }
                acc += len;
            }
            return ivs[ivs.length - 1].end;
        };

        const words: KaraokeWord[] = [];
        let cum = 0;
        for (let k = 0; k < toks.length; k++) {
            const from = (voiced * cum) / totalW;
            cum += weights[k];
            const to = (voiced * cum) / totalW;
            const ws = timeAt(from, true);
            const we = Math.max(ws + 0.04, timeAt(to, false));
            words.push({ text: toks[k], start: ws, end: we });
        }

        const lineStart = words[0].start;
        const lineEnd = Math.max(lineStart + 0.4, Math.min(words[words.length - 1].end + 0.3, b));
        out.push({ ...src, start: lineStart, end: lineEnd, words });
    }
    return out;
}