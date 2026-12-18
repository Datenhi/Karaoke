/** Форматирование секунд в mm:ss */
export function fmtTime(sec: number | null | undefined): string {
    if (sec === null || sec === undefined || !Number.isFinite(sec)) return "--:--";
    const s = Math.max(0, Math.floor(sec));
    const m = Math.floor(s / 60);
    return `${String(m).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

/** mm:ss.cc для редактора */
export function fmtTimeMs(sec: number | null | undefined): string {
    if (sec === null || sec === undefined || !Number.isFinite(sec) || sec < 0) return "--:--.--";
    const m = Math.floor(sec / 60);
    const s = sec - m * 60;
    return `${String(m).padStart(2, "0")}:${s.toFixed(2).padStart(5, "0")}`;
}

/** Человекочитаемая длительность */
export function fmtDuration(sec: number | null | undefined): string {
    if (!sec) return "—";
    if (sec < 60) return `${Math.round(sec)} сек`;
    return fmtTime(sec);
}

export function fmtScore(score: number): string {
    return (score / 100).toFixed(2).replace(".", ",");
}

export function fmtDate(iso: string): string {
    const d = new Date(iso);
    return d.toLocaleDateString("ru-RU", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}

/** Оценка-ранг по баллам 0..10000 (шкала качества: золото → зелёный → голубой → янтарь → оранжевый → красный) */
export function scoreRank(score: number): { label: string; color: string } {
    if (score >= 9200) return { label: "S", color: "#ffd166" };
    if (score >= 8200) return { label: "A", color: "#7ed99a" };
    if (score >= 6800) return { label: "B", color: "#6fd6df" };
    if (score >= 5000) return { label: "C", color: "#f0b429" };
    if (score >= 2500) return { label: "D", color: "#ee9b4e" };
    return { label: "E", color: "#f2705f" };
}