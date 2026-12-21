import type { KaraokeWord } from "./types";


const VOWELS = /[аеёиоуыэюяaeiouyàéèüöä]/gi;

export function syllables(word: string): number {
    const m = word.match(VOWELS);
    return Math.max(1, m ? m.length : 1);
}

export function distributeWords(text: string, start: number, end: number): KaraokeWord[] {
    const words = text.split(/\s+/).filter(Boolean).map((w) => w.slice(0, 80));
    if (words.length === 0) return [];

    const weights = words.map(syllables);
    const total = weights.reduce((a, b) => a + b, 0);
    const dur = Math.max(0.2, end - start);

    let t = start;
    return words.map((w, i) => {
        const d = (dur * weights[i]) / total;
        const word: KaraokeWord = { text: w, start: t, end: t + d };
        t += d;
        return word;
    });
}