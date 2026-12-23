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
        if (m === null || m < VOICE_LO || m > VOICE_HI) continue;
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

/** Отобразить долю озвученного времени [0..voiced] в момент внутри отрезков */
function mapVoicedTime(ivs: VoicedSegment[], p: number, preferNext: boolean): number {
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
}

/**
 * Уточнить тайминги слов по озвученным сегментам контура вокала.
 *
 * Зачем: пословные тайминги из распознавания (whisper) плывут относительно
 * реального пения — VAD обрезает атаки начала фраз (слово «прилетает» позже
 * пения), кап длительности (2.5 с) режет выдержанные ноты (заливка давно
 * закончилась, а нота ещё тянется), а нераспознанные слова раскладываются
 * слоговой эвристикой по всей паузе — отсюда «слова то летят быстрее,
 * то медленнее вокала». Контур основного тона (pitch.json) — независимая
 * опора о том, где реально поют, и он есть для любого трека.
 *
 * Два прохода:
 *  1. Каждое слово со голосовой опорой: сегмент — наибольшее пересечение
 *     с расширенным окном (±0.25 с). Начало прижимается к началу сегмента
 *     (в обе стороны, назад — не дальше предыдущего слова), конец тянется
 *     за выдержанной нотой (до начала следующего слова), хвост в паузе
 *     больше 0.4 с подрезается.
 *  2. Слова вовсе без голоса в окне: раскладываются по кумулятивному
 *     времени реального пения между соседними «звучащими» словами — так
 *     нераспознанные слова садятся на фактическое пение, а не ползут
 *     по тишине. Если пения в промежутке нет — тайминги не трогаем.
 */
export function refineWordsByPitch(lines: KaraokeLine[], contour: PitchContour): KaraokeLine[] {
    const segs = buildVoicedSegments(contour, 0.22, 0.1);
    if (segs.length === 0) return lines;

    const out: KaraokeLine[] = [];
    let prevEnd: number | null = null;
    let segFrom = 0; // сегменты до этого индекса точно закончились раньше окна

    for (const line of lines) {
        if (line.words.length === 0) {
            out.push({ ...line });
            prevEnd = Math.max(prevEnd ?? -1, line.end);
            continue;
        }

        // проход 1: прижать границы слов к реальному пению
        const words: KaraokeWord[] = [];
        const voicedOk: boolean[] = [];
        for (let wi = 0; wi < line.words.length; wi++) {
            const w = line.words[wi];
            const next = line.words[wi + 1];
            const cap = next ? next.start : line.end;
            let s = w.start;
            let e = w.end;

            const widen = 0.25;
            const a0 = Math.max(prevEnd ?? 0, w.start - widen);
            const b0 = Math.min(cap, w.end + widen);
            while (segFrom < segs.length && segs[segFrom].end <= a0) segFrom++;
            let bestSeg: VoicedSegment | null = null;
            let bestLen = 0;
            for (let k = segFrom; k < segs.length; k++) {
                const seg = segs[k];
                if (seg.start >= b0) break;
                const len = Math.min(seg.end, b0) - Math.max(seg.start, a0);
                if (len > bestLen) {
                    bestLen = len;
                    bestSeg = seg;
                }
            }
            voicedOk.push(bestLen >= 0.08);

            if (bestSeg && bestLen >= 0.08) {
                const win = Math.max(0.08, w.end - w.start);
                const snap = Math.min(0.8, Math.max(0.15, win * 0.5));
                // начало: окно рядом с началом реальной ноты — прижимаем
                // (VAD обрезает атаку → позже; раскладка → раньше/позже)
                const headDist = bestSeg.start - w.start;
                if (headDist !== 0 && Math.abs(headDist) <= snap) {
                    s = Math.max(0, bestSeg.start - 0.03);
                }
                // конец: нота тянется дольше окна (кап длительности) —
                // тянем заливку за нотой; дальше следующего слова не зайдём
                if (bestSeg.end > e) e = bestSeg.end;
                // голова в паузе: вокал молчит заметно дольше начала окна —
                // слово положили раньше пения, прижимаем начало к ноте
                const headPause = bestSeg.start - w.start;
                if (headPause > 0.4 && win > 0.35) {
                    s = Math.max(s, bestSeg.start - 0.08);
                }
                // хвост в паузе: вокал стих задолго до конца окна —
                // подрезаем, заливка не должна ползти по тишине
                if (w.end - bestSeg.end > 0.4) e = Math.min(w.end, bestSeg.end + 0.08);
            }

            if (prevEnd !== null && s < prevEnd + 0.02) s = prevEnd + 0.02;
            if (e < s + 0.08) e = s + 0.08;
            const room = cap - 0.02;
            if (room > s && e > room) e = Math.max(s + 0.08, room);

            words.push({ text: w.text, start: s, end: e });
            prevEnd = e;
        }

        // проход 2: слова без голоса в окне — по реальному пению
        // в промежутке между соседними «звучащими» словами
        let i = 0;
        while (i < words.length) {
            if (voicedOk[i]) {
                i++;
                continue;
            }
            let j = i;
            while (j + 1 < words.length && !voicedOk[j + 1]) j++;
            const runLen = j - i + 1;
            const t0 = i > 0 ? words[i - 1].end + 0.02 : words[i].start;
            const t1 =
                j < words.length - 1
                    ? words[j + 1].start - 0.02
                    : Math.max(words[j].end, t0 + 0.06 * runLen);
            if (t1 - t0 >= 0.06 * runLen) {
                const ivs = clipSegs(segs, t0, t1);
                const voiced = ivs.reduce((acc, sg) => acc + (sg.end - sg.start), 0);
                if (voiced >= 0.15) {
                    const weights: number[] = [];
                    for (let k = i; k <= j; k++) weights.push(syllables(words[k].text));
                    const totalW = weights.reduce((x, y) => x + y, 0);
                    let cum = 0;
                    for (let r = 0; r < weights.length; r++) {
                        const from = (voiced * cum) / totalW;
                        cum += weights[r];
                        const to = (voiced * cum) / totalW;
                        const ws = mapVoicedTime(ivs, from, true);
                        const we = Math.max(ws + 0.06, mapVoicedTime(ivs, to, false));
                        words[i + r] = { text: words[i + r].text, start: ws, end: we };
                    }
                }
            }
            i = j + 1;
        }

        // финальная монотонность после всех правок. Левую границу первого
        // слова строки НЕ прижимаем к исходной метке: прижатие атаки назад
        // (VAD whisper срезает начало ноты) важнее строгой привязки к LRC.
        // Налезающие слова сдвигаем вперёд, а не режем уже продлённые концы.
        for (let k = 0; k < words.length; k++) {
            const left = k > 0 ? words[k - 1].end + 0.02 : 0;
            if (words[k].start < left) words[k].start = left;
            if (words[k].end < words[k].start + 0.06) words[k].end = words[k].start + 0.06;
        }
        prevEnd = words[words.length - 1].end;

        const lineStart = words[0].start;
        const lineEnd = Math.max(words[words.length - 1].end, lineStart + 0.4);
        out.push({ ...line, start: lineStart, end: lineEnd, words });
    }
    return out;
}

/** Раскладка строк без меток по реальному пению: общий «бюджет» пения
 *  делится между строками пропорционально слоговому весу, окна идут
 *  последовательно по сегментам (курсор только вперёд), паузы-проигрыши
 *  не занимаются. Слова внутри строки — по доле слогов внутри окна. */
function layoutLinesBySinging(lines: KaraokeLine[], segs: VoicedSegment[]): KaraokeLine[] {
    if (lines.length === 0 || segs.length === 0) return lines;

    const weights = lines.map((l) => {
        const toks = l.text.split(/\s+/).filter(Boolean);
        return Math.max(1, toks.reduce((acc: number, t: string) => acc + syllables(t), 0));
    });
    const totalW = weights.reduce((x, y) => x + y, 0);
    const sung = segs.reduce((acc, s) => acc + (s.end - s.start), 0);
    if (sung <= 0) return lines;

    const out: KaraokeLine[] = [];
    let segIdx = 0;
    let cursor = segs[0].start;

    for (let i = 0; i < lines.length; i++) {
        const share = Math.max(0.4, Math.min(12, (sung * weights[i]) / totalW));
        // набираем share по сегментам от курсора
        let lo: number | null = null;
        let remaining = share;
        while (segIdx < segs.length && remaining > 0) {
            const s = segs[segIdx];
            const start: number = lo === null ? Math.max(s.start, cursor) : cursor;
            if (lo === null) lo = start;
            const avail = s.end - start;
            if (avail <= 0.01) { segIdx++; continue; }
            const take = Math.min(avail, remaining);
            cursor = start + take;
            remaining -= take;
            if (take < avail - 0.01) break;
            segIdx++;
        }
        if (lo === null) lo = Math.max(0, cursor);
        const hi = lo + share;

        // слова внутри окна по слогам
        const toks = lines[i].text.split(/\s+/).filter(Boolean);
        const ws: KaraokeWord[] = [];
        let cum = 0;
        const lineW = weights[i];
        for (const t of toks) {
            const from = (share * cum) / lineW;
            cum += Math.max(1, syllables(t));
            const to = (share * cum) / lineW;
            ws.push({ text: t, start: lo + from, end: Math.max(lo + from + 0.06, lo + to) });
        }
        out.push({ ...lines[i], start: lo, end: Math.max(hi, lo + 0.4), words: ws });
        cursor = Math.max(cursor, hi);
    }
    return out;
}

/**
 * Перестроить тайминги строк и слов по реальному вокалу.
 * Текст не меняется, только start/end. Если вокала нет (контур пуст) —
 * строки возвращаются как есть.
 *
 * Строки без меток (plain-текст из редактора, все start≈0) раскладываются
 * по озвученным сегментам контура пропорционально слоговому весу —
 * как «вокал ведёт» на сервере. Иначе все строки оставались на нуле:
 * оценка сдвига при одинаковых метках бесполезна (проверено: 249 слов
 * Проспала съезжали в 0..0.5 с).
 */
export function alignLinesToVocals(lines: KaraokeLine[], contour: PitchContour): KaraokeLine[] {
    if (lines.length === 0) return lines;
    const segs = buildVoicedSegments(contour);
    if (segs.length === 0) return lines;
    const onsets = segs.map((s) => s.start);

    // plain-текст: все строки на нуле (или почти) — вокал ведёт
    const distinctStarts = new Set(lines.map((l) => Math.round(l.start * 10) / 10));
    const timed = lines.filter((l) => l.start > 0.05).length;
    const unmarked = distinctStarts.size <= Math.max(2, Math.ceil(lines.length * 0.1)) && timed < lines.length * 0.5;
    if (unmarked) {
        return layoutLinesBySinging(lines, segs);
    }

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