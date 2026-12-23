import type { KaraokeLine, KaraokeWord } from "./types";
import { distributeWords } from "./timing";

/**
 * Разбор LRC (обычный и расширенный с пословными метками вида <mm:ss.xx>).
 * Поддерживает несколько меток времени в одной строке и тег [offset:+/-мс].
 */

interface WordTag {
    text: string;
    start: number;
}

interface RawLine {
    text: string;
    time: number;
    wordTags?: WordTag[];
}

function parseTimestamp(m: string, s: string): number {
    const sec = s.replace(":", ".");
    return parseInt(m, 10) * 60 + parseFloat(sec);
}

const LINE_TAG = /\[(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)\]/;
const WORD_TAG = /<(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)>/g;

export function parseLrc(content: string): { lines: KaraokeLine[]; title?: string; artist?: string } {
    const rawLines: RawLine[] = [];
    let offsetMs = 0;
    let title: string | undefined;
    let artist: string | undefined;

    for (const raw of content.split(/\r?\n/)) {
        const line = raw.trim();
        if (!line) continue;

        // Сначала убираем все метки времени [..] в начало строки
        const times: number[] = [];
        let rest = line;
        let m: RegExpMatchArray | null;
        for (;;) {
            m = rest.match(LINE_TAG);
            if (!m) break;
            // метка должна быть в начале (допускаем пробелы)
            if (rest.slice(0, m.index ?? 0).trim().length > 0) break;
            times.push(parseTimestamp(m[1], m[2]));
            rest = rest.slice((m.index ?? 0) + m[0].length);
        }
        if (times.length === 0) {
            const meta = rest.match(/^\[(ti|ar|al|by|offset|length|re|ve):(.*)\]$/i);
            if (meta) {
                const key = meta[1].toLowerCase();
                const val = meta[2].trim();
                if (key === "offset") {
                    const off = parseFloat(val);
                    if (!Number.isNaN(off)) offsetMs = off;
                } else if (key === "ti") title = val;
                else if (key === "ar") artist = val;
            }
            continue;
        }
        const textPart = rest.replace(/\s+/g, " ").trim();
        if (!textPart) continue;

        // Расширенный LRC: пословные метки <mm:ss.xx>
        const wordTags: WordTag[] = [];
        let cursor = 0;
        let lastEnd = 0;
        WORD_TAG.lastIndex = 0;
        let wmatch: RegExpExecArray | null;
        let hasWordTags = false;
        while ((wmatch = WORD_TAG.exec(textPart)) !== null) {
            hasWordTags = true;
            const between = textPart.slice(lastEnd, wmatch.index);
            if (wmatch.index === 0) {
                // метка в начале строки
                cursor = parseTimestamp(wmatch[1], wmatch[2]);
                lastEnd = wmatch.index + wmatch[0].length;
                continue;
            }
            if (between.trim()) {
                wordTags.push({ text: between.trim(), start: cursor });
            }
            cursor = parseTimestamp(wmatch[1], wmatch[2]);
            lastEnd = wmatch.index + wmatch[0].length;
        }
        if (hasWordTags) {
            const tail = textPart.slice(lastEnd).trim();
            if (tail) wordTags.push({ text: tail, start: cursor });
            if (wordTags.length > 0) {
                for (const t of times) {
                    rawLines.push({
                        text: wordTags.map((w) => w.text).join(" "),
                        time: t,
                        wordTags: wordTags.map((w) => ({ text: w.text, start: w.start })),
                    });
                }
                continue;
            }
        }

        for (const t of times) rawLines.push({ text: textPart, time: t });
    }

    if (offsetMs !== 0) {
        // По спецификации LRC [offset:+500] означает «сдвинуть текст РАНЬШЕ на
        // 500 мс» (метки в файле на 500 мс позже реального пения), поэтому
        // из меток ВЫЧИТАЕМ offset. Раньше знак был обратным — текст уезжал
        // на секунду от вокала из-за одного тега.
        const off = -offsetMs / 1000;
        for (const l of rawLines) {
            l.time = Math.max(0, l.time + off);
            if (l.wordTags) l.wordTags = l.wordTags.map((w) => ({ ...w, start: Math.max(0, w.start + off) }));
        }
    }

    rawLines.sort((a, b) => a.time - b.time);

    const raw = rawLines.map((l) => ({
        text: l.text,
        start: l.time,
        end: 0,
        words: (l.wordTags ?? []).map((w) => ({ text: w.text, start: w.start, end: 0 })),
    }));

    const lines = finalizeLines(raw);
    return { lines, title, artist };
}

/**
 * Превращает «сырые» строки (text + start, end=0) в полноценные KaraokeLine:
 * вычисляет конец строки и раскидывает слова по слогам.
 */
export function finalizeLines(
    raw: { text: string; start: number; end: number; words: KaraokeWord[] }[],
): KaraokeLine[] {
    const lines = raw
        .filter((l) => l.text.trim().length > 0 && l.start >= 0)
        .sort((a, b) => a.start - b.start);

    for (let i = 0; i < lines.length; i++) {
        const cur = lines[i];
        const next = lines[i + 1];
        if (next) {
            cur.end = Math.max(cur.start + 0.4, next.start - 0.08);
        } else {
            cur.end = cur.start + 4.5;
        }
        if (cur.words.length > 1 || (cur.words.length === 1 && cur.words[0].start > cur.start)) {
            // пословные метки уже есть — дополняем концы
            for (let w = 0; w < cur.words.length; w++) {
                const wn = cur.words[w + 1];
                if (wn) {
                    cur.words[w].end = wn.start;
                } else {
                    cur.words[w].end = Math.max(cur.start + 0.3, cur.end);
                }
            }
            const last = cur.words[cur.words.length - 1];
            if (last && last.end - last.start < 0.15) last.end = cur.end;
            cur.text = cur.words.map((w) => w.text).join(" ");
        } else {
            cur.words = distributeWords(cur.text, cur.start, cur.end);
        }
    }
    return lines;
}

export function lyricsToLrc(lines: KaraokeLine[]): string {
    const fmt = (t: number) => {
        const m = Math.floor(t / 60);
        const s = t - m * 60;
        return `${String(m).padStart(2, "0")}:${s.toFixed(2).padStart(5, "0")}`;
    };
    return lines.map((l) => `[${fmt(l.start)}]${l.text}`).join("\n");
}

/** Простой текст (по строке на фразу) в «сырые» строки без таймингов (start=-1) */
export function plainTextToRawLines(text: string): { text: string; start: number; end: number; words: KaraokeWord[] }[] {
    return text
        .split(/\r?\n/)
        .map((l) => l.replace(/\s+/g, " ").trim())
        .filter((l) => l.length > 0)
        .map((l) => ({ text: l, start: -1, end: 0, words: [] }));
}