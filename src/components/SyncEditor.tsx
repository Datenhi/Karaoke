"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import type { KaraokeLine, LyricsData } from "@/lib/types";
import { finalizeLines } from "@/lib/lrc";
import { fmtTime, fmtTimeMs } from "@/lib/format";
import { CheckIcon, PauseIcon, PlayIcon } from "./icons";

/**
 * Редактор синхронизации: слушаем трек и нажатием пробела отмечаем,
 * когда начинается каждая строка. Слова внутри строки раскидываются
 * по слогам автоматически.
 */

export default function SyncEditor({
                                       trackId,
                                       title,
                                       initialLyrics,
                                       initialText,
                                   }: {
    trackId: string;
    title: string;
    initialLyrics: LyricsData | null;
    initialText: string;
}) {
    const router = useRouter();
    const [lines, setLines] = useState<string[]>(() => {
        if (initialLyrics && initialLyrics.lines.length > 0) return initialLyrics.lines.map((l) => l.text);
        return initialText.split(/\r?\n/).filter(Boolean);
    });
    const [stamps, setStamps] = useState<(number | null)[]>(() => {
        if (initialLyrics && initialLyrics.lines.length > 0) return initialLyrics.lines.map((l) => l.start);
        return [];
    });
    const [text, setText] = useState("");
    const [playing, setPlaying] = useState(false);
    const [time, setTime] = useState(0);
    const [duration, setDuration] = useState(0);
    const [playSource, setPlaySource] = useState(true); // оригинал (с вокалом) удобнее для разметки
    const [saving, setSaving] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [editMode, setEditMode] = useState(initialLyrics === null); // режим ввода текста vs разметки
    const audioRef = useRef<HTMLAudioElement>(null);
    const listRef = useRef<HTMLDivElement>(null);
    const fromStorage = useRef(false);

    // восстановить черновик текста из sessionStorage
    useEffect(() => {
        const draft = sessionStorage.getItem(`karaoke:paste:${trackId}`);
        if (!draft) return;
        fromStorage.current = true;
        sessionStorage.removeItem(`karaoke:paste:${trackId}`);
        const t = setTimeout(() => setText(draft), 0);
        return () => clearTimeout(t);
    }, [trackId]);

    const currentLineIdx = useMemo(() => {
        // текущая строка = первая без отметки
        const idx = stamps.findIndex((s) => s === null);
        return idx === -1 ? stamps.length : idx;
    }, [stamps]);

    const allStamped = lines.length > 0 && stamps.length === lines.length && stamps.every((s) => s !== null);

    // воспроизведение
    useEffect(() => {
        const a = audioRef.current;
        if (!a) return;
        // метаданные могли загрузиться до монтирования эффекта — обновляем отложенно
        let rafId = 0;
        if (a.readyState >= 1 && Number.isFinite(a.duration)) {
            rafId = requestAnimationFrame(() => setDuration(a.duration));
        }
        const onTime = () => setTime(a.currentTime);
        const onPlay = () => setPlaying(true);
        const onPause = () => setPlaying(false);
        const onMeta = () => setDuration(a.duration);
        const onEnd = () => setPlaying(false);
        a.addEventListener("timeupdate", onTime);
        a.addEventListener("seeked", onTime);
        a.addEventListener("play", onPlay);
        a.addEventListener("pause", onPause);
        a.addEventListener("loadedmetadata", onMeta);
        a.addEventListener("ended", onEnd);
        return () => {
            if (rafId) cancelAnimationFrame(rafId);
            a.removeEventListener("timeupdate", onTime);
            a.removeEventListener("seeked", onTime);
            a.removeEventListener("play", onPlay);
            a.removeEventListener("pause", onPause);
            a.removeEventListener("loadedmetadata", onMeta);
            a.removeEventListener("ended", onEnd);
        };
    }, []);

    // высокая частота обновления времени во время игры
    useEffect(() => {
        if (!playing) return;
        let raf = 0;
        const loop = () => {
            const a = audioRef.current;
            if (a) setTime(a.currentTime);
            raf = requestAnimationFrame(loop);
        };
        raf = requestAnimationFrame(loop);
        return () => cancelAnimationFrame(raf);
    }, [playing]);

    const applyText = useCallback(() => {
        const parsed = text
            .split(/\r?\n/)
            .map((l) => l.replace(/\s+/g, " ").trim())
            .filter(Boolean);
        if (parsed.length === 0) {
            setError("Вставьте текст песни — по строке на фразу");
            return;
        }
        setLines(parsed);
        setStamps(parsed.map(() => null));
        setError(null);
        setEditMode(false);
    }, [text]);

    const togglePlay = useCallback(() => {
        const a = audioRef.current;
        if (!a) return;
        if (a.paused) void a.play();
        else a.pause();
    }, []);

    const seek = useCallback((t: number) => {
        const a = audioRef.current;
        if (!a) return;
        a.currentTime = t;
        setTime(t);
    }, []);

    const stamp = useCallback(() => {
        const a = audioRef.current;
        if (!a) return;
        const t = a.currentTime;
        setStamps((prev) => {
            const next = lines.map((_, i) => prev[i] ?? null);
            const idx = next.findIndex((s) => s === null);
            if (idx === -1) return next;
            // отметки должны возрастать
            const last = idx > 0 ? next[idx - 1] : null;
            next[idx] = last !== null && t <= last ? last + 0.15 : Math.max(0, t);
            return next;
        });
    }, [lines]);

    const undoStamp = useCallback(() => {
        setStamps((prev) => {
            const next = [...prev];
            for (let i = next.length - 1; i >= 0; i--) {
                if (next[i] !== null) {
                    next[i] = null;
                    break;
                }
            }
            return next;
        });
    }, []);

    const clearAll = useCallback(() => {
        setStamps(lines.map(() => null));
    }, [lines]);

    // клавиатура
    useEffect(() => {
        const onKey = (e: KeyboardEvent) => {
            const target = e.target as HTMLElement;
            const typing = target.tagName === "TEXTAREA" || target.tagName === "INPUT";
            if (typing) return;
            if (e.code === "Space") {
                e.preventDefault();
                if (!audioRef.current?.paused) stamp();
                else togglePlay();
            } else if (e.code === "ArrowLeft") {
                seek(Math.max(0, (audioRef.current?.currentTime ?? 0) - 3));
            } else if (e.code === "ArrowRight") {
                seek(Math.min(duration, (audioRef.current?.currentTime ?? 0) + 3));
            } else if (e.key.toLowerCase() === "p" || e.key.toLowerCase() === "з") {
                togglePlay();
            }
        };
        window.addEventListener("keydown", onKey);
        return () => window.removeEventListener("keydown", onKey);
    }, [stamp, togglePlay, seek, duration]);

    // автоскролл к текущей строке
    useEffect(() => {
        const el = listRef.current?.querySelector<HTMLElement>(`[data-idx="${currentLineIdx}"]`);
        el?.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }, [currentLineIdx]);

    const save = useCallback(async () => {
        if (!allStamped) return;
        setSaving(true);
        setError(null);
        try {
            const raw = lines.map((text, i) => ({ text, start: stamps[i] as number, end: 0, words: [] }));
            const final: KaraokeLine[] = finalizeLines(raw);
            const r = await fetch(`/api/tracks/${trackId}`, {
                method: "PATCH",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    lyrics: {
                        source: "editor",
                        lines: final.map((l) => ({ text: l.text, start: l.start, end: l.end, words: l.words })),
                    },
                }),
            });
            if (!r.ok) throw new Error("Не удалось сохранить");
            router.push(`/tracks/${trackId}`);
        } catch (e) {
            setError(e instanceof Error ? e.message : "Ошибка");
            setSaving(false);
        }
    }, [allStamped, lines, stamps, trackId, router]);

    const switchAudio = useCallback(() => {
        const a = audioRef.current;
        if (!a) return;
        const t = a.currentTime;
        const wasPlaying = !a.paused;
        setPlaySource((v) => {
            const next = !v;
            // перезагрузка с сохранением позиции
            setTimeout(() => {
                const el = audioRef.current;
                if (!el) return;
                el.load();
                el.currentTime = t;
                if (wasPlaying) void el.play();
            }, 0);
            return next;
        });
    }, []);

    return (
        <div className="space-y-5">
            <div className="card p-6 rise">
                <h1 className="text-xl font-bold">Редактор синхронизации</h1>
                <p className="text-sm text-[var(--muted)] mt-1">
                    «{title}» — слушайте трек и жмите <kbd className="px-1.5 py-0.5 rounded bg-white/10 border border-white/15 text-xs">Пробел</kbd> в момент начала каждой строки.
                    Слова внутри строки получат тайминги автоматически (по слогам).
                </p>

                {/* Плеер */}
                <div className="mt-5">
                    <div className="flex items-center gap-3">
                        <button className="btn-primary w-11 h-11 !rounded-full flex items-center justify-center shrink-0" onClick={togglePlay}>
                            {playing ? <PauseIcon width={18} height={18} /> : <PlayIcon width={18} height={18} />}
                        </button>
                        <div className="flex-1">
                            <input
                                type="range"
                                min={0}
                                max={duration || 0}
                                step={0.01}
                                value={time}
                                onChange={(e) => seek(parseFloat(e.target.value))}
                                className="w-full accent-accent"
                            />
                        </div>
                        <span className="text-xs font-mono text-[var(--muted)] tabular-nums">
              {fmtTimeMs(time)} / {fmtTime(duration)}
            </span>
                    </div>
                    <audio
                        ref={audioRef}
                        preload="auto"
                        src={`/api/tracks/${trackId}/audio/${playSource ? "source" : "instrumental"}`}
                        className="hidden"
                    />
                    <button className="btn-ghost mt-3 px-4 py-1.5 text-xs" onClick={switchAudio}>
                        Играет: {playSource ? "оригинал (с вокалом)" : "минус"} — переключить
                    </button>
                </div>
            </div>

            {editMode ? (
                // Ввод текста
                <div className="card p-6">
                    <h2 className="font-bold mb-2">1. Вставьте текст песни</h2>
                    <p className="text-xs text-[var(--muted)] mb-3">Каждая строка файла = одна строка караоке</p>
                    <textarea
                        className="input w-full h-64 resize-y text-sm leading-relaxed"
                        placeholder={"Первая строка песни\nВторая строка песни\n…"}
                        value={text}
                        onChange={(e) => setText(e.target.value)}
                        autoFocus
                    />
                    <button className="btn-primary px-6 py-2.5 text-sm mt-3" onClick={applyText} disabled={!text.trim()}>
                        Далее — к разметке
                    </button>
                    {error && <p className="text-sm text-bad mt-3">{error}</p>}
                </div>
            ) : (
                <>
                    {/* Кнопка разметки */}
                    <div className="card p-6">
                        <div className="flex flex-col sm:flex-row items-center gap-4">
                            <button
                                className="btn-primary flex-1 py-6 text-lg w-full sm:w-auto"
                                onClick={stamp}
                                disabled={allStamped}
                            >
                                Отметить начало строки
                                <span className="block text-xs font-normal opacity-70 mt-0.5">или клавиша Пробел</span>
                            </button>
                            <div className="text-sm text-[var(--muted)] space-y-1">
                                <p>
                                    Размечено: <span className="text-white font-semibold tabular-nums">{stamps.filter(Boolean).length}</span> из {lines.length}
                                </p>
                                <p className="text-xs">
                                    <kbd className="px-1.5 py-0.5 rounded bg-white/10 border border-white/15">P</kbd> пауза ·{" "}
                                    <kbd className="px-1.5 py-0.5 rounded bg-white/10 border border-white/15">←→</kbd> ±3с
                                </p>
                            </div>
                            <div className="flex gap-2">
                                <button className="btn-ghost px-4 py-2 text-xs" onClick={undoStamp}>
                                    Отменить последнюю
                                </button>
                                <button className="btn-ghost px-4 py-2 text-xs" onClick={clearAll}>
                                    Сбросить
                                </button>
                            </div>
                        </div>
                    </div>

                    {/* Список строк */}
                    <div className="card p-4" ref={listRef}>
                        <div className="max-h-[46vh] overflow-y-auto space-y-1 pr-1">
                            {lines.map((line, i) => {
                                const st = stamps[i];
                                const isCurrent = i === currentLineIdx;
                                return (
                                    <div
                                        key={i}
                                        data-idx={i}
                                        className={`flex items-center gap-3 rounded-xl px-4 py-2.5 border transition-colors ${
                                            isCurrent
                                                ? "border-accent-line bg-accent-soft"
                                                : st !== null
                                                    ? "border-white/[0.07] bg-white/[0.02]"
                                                    : "border-white/[0.07]"
                                        }`}
                                    >
                    <span className="text-xs font-mono tabular-nums text-[var(--muted)] w-16 shrink-0">
                      {st !== null ? fmtTimeMs(st) : "--:--.--"}
                    </span>
                                        <button
                                            className="flex-1 text-left text-sm truncate hover:text-accent transition-colors"
                                            onClick={() => seek(st !== null ? st : 0)}
                                            title="Прослушать с этого места"
                                        >
                                            {line}
                                        </button>
                                        {st !== null && (
                                            <button
                                                className="text-xs text-[var(--muted)] hover:text-bad transition-colors shrink-0"
                                                onClick={() => setStamps((prev) => prev.map((v, j) => (j === i ? null : v)))}
                                            >
                                                сброс
                                            </button>
                                        )}
                                        {isCurrent && <span className="w-1.5 h-1.5 rounded-full bg-accent pulse-dot shrink-0" />}
                                    </div>
                                );
                            })}
                        </div>
                    </div>

                    <div className="flex items-center gap-3">
                        <button className="btn-primary px-7 py-3 inline-flex items-center gap-2" onClick={save} disabled={!allStamped || saving}>
                            <CheckIcon width={18} height={18} />
                            {saving ? "Сохранение…" : "Сохранить и вернуться"}
                        </button>
                        {!allStamped && (
                            <p className="text-sm text-[var(--muted)]">
                                Отметьте все строки ({lines.length - stamps.filter(Boolean).length} осталось), чтобы сохранить
                            </p>
                        )}
                        {error && <p className="text-sm text-bad">{error}</p>}
                    </div>
                </>
            )}
        </div>
    );
}