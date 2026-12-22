"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import type { AlignState, LyricsHit, TrackDetail } from "@/lib/types";
import { parseLrc } from "@/lib/lrc";
import { fmtDate, fmtDuration, fmtScore, scoreRank } from "@/lib/format";
import { MicIcon, MusicIcon, PlayIcon, SearchIcon, SparkIcon, TrashIcon, UsersIcon } from "./icons";

const STAGE_LABELS: Record<string, string> = {
    queue: "В очереди",
    separation: "Разделение минуса и вокала (AI)",
    pitch: "Анализ мелодии вокала",
    encode: "Кодирование аудио",
    done: "Готово",
};

type LyricsSearch =
    | { kind: "idle" }
    | { kind: "searching" }
    | { kind: "candidates"; results: LyricsHit[]; note: string | null }
    | { kind: "empty" }
    | { kind: "error"; message: string };

export default function TrackDetailClient({ initial }: { initial: TrackDetail }) {
    const router = useRouter();
    const [track, setTrack] = useState<TrackDetail>(initial);
    const [lyricsText, setLyricsText] = useState("");
    const [lrcError, setLrcError] = useState<string | null>(null);
    const [savingLyrics, setSavingLyrics] = useState(false);
    const [lyricsSearch, setLyricsSearch] = useState<LyricsSearch>({ kind: "idle" });
    const [part, setPart] = useState<"instrumental" | "vocals" | "source">("instrumental");
    const audioRef = useRef<HTMLAudioElement>(null);
    const [confirmDelete, setConfirmDelete] = useState(false);

    // Поллинг статуса обработки
    useEffect(() => {
        if (track.status !== "processing") return;
        let alive = true;
        const poll = async () => {
            let errors = 0;
            while (alive) {
                await new Promise((r) => setTimeout(r, 1500));
                if (!alive) return;
                try {
                    const r = await fetch(`/api/tracks/${track.id}`, { cache: "no-store" });
                    if (r.status === 404) {
                        // трек исчез из базы — не молчим и не зависаем на «обрабатывается»
                        setTrack((prev) => ({
                            ...prev,
                            status: "failed",
                            error: "Трек исчез из библиотеки: возможно, приложение перезапускалось во время обработки или данные были сброшены.",
                        }));
                        return;
                    }
                    if (!r.ok) {
                        // сервер моргнул — даём несколько попыток, потом прекращаем опрос
                        if (++errors >= 10) return;
                        continue;
                    }
                    errors = 0;
                    const t: TrackDetail = await r.json();
                    setTrack(t);
                    if (t.status !== "processing") return;
                } catch {
                    /* сеть могла моргнуть — попробуем ещё раз */
                    if (++errors >= 10) return;
                }
            }
        };
        poll();
        return () => {
            alive = false;
        };
    }, [track.status, track.id]);

    // Смена дорожки прослушивания
    useEffect(() => {
        const a = audioRef.current;
        if (a) {
            a.load();
        }
    }, [part]);

    // Пословное выравнивание текста по вокалу: статус + ручной запуск
    const [align, setAlign] = useState<AlignState | null>(null);
    useEffect(() => {
        if (track.status !== "ready" || !track.hasLyrics || track.lyrics?.source === "word-lrc") {
            setAlign(null);
            return;
        }
        let alive = true;
        let timer: ReturnType<typeof setTimeout> | null = null;
        const stop = () => {
            if (timer) clearTimeout(timer);
            timer = null;
        };
        const tick = async () => {
            try {
                const r = await fetch(`/api/tracks/${track.id}/align`, { cache: "no-store" });
                if (!r.ok) {
                    stop();
                    return;
                }
                const d = (await r.json()) as AlignState;
                if (!alive) return;
                setAlign(d);
                if (d.state === "running") timer = setTimeout(tick, 2500);
                else stop();
            } catch {
                stop();
            }
        };
        void tick();
        return () => {
            alive = false;
            stop();
        };
    }, [track.id, track.status, track.hasLyrics, track.lyrics]);

    const runAlign = useCallback(async () => {
        try {
            const r = await fetch(`/api/tracks/${track.id}/align`, { method: "POST" });
            if (r.ok) {
                setAlign(await r.json());
            } else {
                const d = (await r.json().catch(() => null)) as { error?: string } | null;
                setLrcError(d?.error ?? "Не удалось запустить выравнивание");
            }
        } catch {
            setLrcError("Не удалось запустить выравнивание");
        }
    }, [track.id]);

    const saveLyrics = useCallback(
        async (lyrics: unknown) => {
            setSavingLyrics(true);
            setLrcError(null);
            try {
                const r = await fetch(`/api/tracks/${track.id}`, {
                    method: "PATCH",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ lyrics }),
                });
                if (!r.ok) throw new Error("Не удалось сохранить текст");
                const t: TrackDetail = await r.json();
                setTrack(t);
            } catch (e) {
                setLrcError(e instanceof Error ? e.message : "Ошибка");
            } finally {
                setSavingLyrics(false);
            }
        },
        [track.id],
    );

    const onLrcFile = useCallback(
        async (file: File) => {
            setLrcError(null);
            const text = await file.text();
            const { lines, title, artist } = parseLrc(text);
            if (lines.length === 0) {
                setLrcError("В файле не найдено строк с метками времени [мм:сс]. Загрузите корректный .lrc или воспользуйтесь редактором.");
                return;
            }
            const body = {
                source: lines.some((l) => l.words.length > 0 && l.words[0].start >= l.start - 0.01 && l.words[0].start <= l.start + 0.01) ? "lrc" : "lrc",
                lines: lines.map((l) => ({ text: l.text, start: l.start, end: l.end, words: l.words })),
                ...(title || artist ? { metaTitle: title, metaArtist: artist } : {}),
            };
            await saveLyrics({ ...body, source: "lrc" });
            // если в lrc были теги ti/ar и поля пустые — обновим
            if ((title || artist) && (!track.artist || track.title === "Без названия")) {
                const r = await fetch(`/api/tracks/${track.id}`, {
                    method: "PATCH",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ title: track.title === "Без названия" ? title || track.title : track.title, artist: artist || track.artist }),
                });
                if (r.ok) setTrack(await r.json());
            }
        },
        [saveLyrics, track.id, track.title, track.artist],
    );

    /** Применяет найденный LRC как текст трека (слова внутри строк раскидываются по слогам). */
    const applyLrcText = useCallback(
        async (lrc: string): Promise<boolean> => {
            const { lines } = parseLrc(lrc);
            if (lines.length === 0) return false;
            await saveLyrics({
                source: "online",
                lines: lines.map((l) => ({ text: l.text, start: l.start, end: l.end, words: l.words })),
            });
            return true;
        },
        [saveLyrics],
    );

    /** Поиск текста в онлайн-базе; auto=true — тихо применить самый подходящий вариант. */
    const runLyricsSearch = useCallback(
        async (auto: boolean): Promise<void> => {
            setLyricsSearch({ kind: "searching" });
            setLrcError(null);
            try {
                const qs = new URLSearchParams({ title: track.title });
                if (track.artist) qs.set("artist", track.artist);
                if (track.durationSec) qs.set("duration", String(Math.round(track.durationSec)));
                const r = await fetch(`/api/lyrics/search?${qs}`, { cache: "no-store" });
                if (!r.ok) throw new Error();
                const data = (await r.json()) as { results?: LyricsHit[]; warning?: string };
                const results = data.results ?? [];
                if (results.length === 0) {
                    setLyricsSearch({ kind: "empty" });
                    return;
                }
                if (auto) {
                    const best = results[0];
                    const diff =
                        track.durationSec != null && best.duration != null
                            ? Math.abs(best.duration - track.durationSec)
                            : null;
                    // уверены, если длительность совпала (±5 с) или вариант единственный
                    if (results.length === 1 || (diff !== null && diff <= 5)) {
                        if (await applyLrcText(best.syncedLyrics)) {
                            setLyricsSearch({ kind: "idle" });
                            return;
                        }
                    }
                    setLyricsSearch({
                        kind: "candidates",
                        results,
                        note: "Автоматический выбор неуверенный — проверьте длительность и выберите вариант",
                    });
                    return;
                }
                setLyricsSearch({ kind: "candidates", results, note: null });
            } catch {
                setLyricsSearch({ kind: "error", message: "Онлайн-поиск недоступен — проверьте подключение к интернету" });
            }
        },
        [track.title, track.artist, track.durationSec, applyLrcText],
    );

    // Готовый трек без текста — сразу ищем синхронизацию в онлайн-базе
    useEffect(() => {
        if (track.status !== "ready" || track.hasLyrics) return;
        if (!track.artist && track.title === "Без названия") return; // искать не по чему
        const flag = `karaoke:lrcsearch:${track.id}`;
        try {
            if (sessionStorage.getItem(flag)) return; // в этой сессии уже искали
            sessionStorage.setItem(flag, "1");
        } catch {
            /* sessionStorage недоступен — просто ищем */
        }
        void runLyricsSearch(true);
    }, [track.status, track.hasLyrics, track.id, track.title, track.artist, runLyricsSearch]);

    const onPasteText = useCallback(() => {
        const text = lyricsText.trim();
        if (!text) {
            setLrcError("Вставьте текст песни — по строке на фразу");
            return;
        }
        sessionStorage.setItem(`karaoke:paste:${track.id}`, text);
        router.push(`/tracks/${track.id}/sync`);
    }, [lyricsText, track.id, router]);

    const onDelete = useCallback(async () => {
        if (!confirmDelete) {
            setConfirmDelete(true);
            setTimeout(() => setConfirmDelete(false), 3000);
            return;
        }
        await fetch(`/api/tracks/${track.id}`, { method: "DELETE" });
        router.push("/");
        router.refresh();
    }, [confirmDelete, track.id, router]);

    // ---------------- Обработка ----------------
    if (track.status === "processing") {
        const st = track.pipeline;
        const stageKey = st?.stage ?? "queue";
        const progress = st?.progress ?? 0.03;
        return (
            <div className="card p-8 text-center rise">
                <div className="w-16 h-16 mx-auto rounded-2xl bg-accent flex items-center justify-center text-accent-ink mb-4">
                    <SparkIcon width={30} height={30} />
                </div>
                <h1 className="text-2xl font-bold">{track.title}</h1>
                <p className="text-[var(--muted)] mt-1">{track.artist || "неизвестный исполнитель"}</p>

                <div className="max-w-md mx-auto mt-8 space-y-3">
                    {(["separation", "pitch", "encode"] as const).map((s) => {
                        const order = ["queue", "separation", "pitch", "encode", "done"];
                        const cur = order.indexOf(stageKey);
                        const myIdx = order.indexOf(s);
                        const isActive = myIdx === cur;
                        const isDone = myIdx < cur || stageKey === "done";
                        return (
                            <div
                                key={s}
                                className={`flex items-center gap-3 rounded-xl px-4 py-3 border transition-colors ${
                                    isActive ? "border-accent-line bg-accent-soft" : isDone ? "border-good/30 bg-good/5" : "border-white/10 bg-white/[0.02]"
                                }`}
                            >
                                <span className={`w-2 h-2 rounded-full ${isActive ? "bg-accent pulse-dot" : isDone ? "bg-good" : "bg-white/20"}`} />
                                <span className={`text-sm ${isActive ? "font-semibold" : "text-[var(--muted)]"}`}>
                  {STAGE_LABELS[s]}
                </span>
                                {isDone && <span className="ml-auto text-xs text-good">готово</span>}
                            </div>
                        );
                    })}
                </div>

                <div className="max-w-md mx-auto mt-6">
                    <div className="h-2.5 rounded-full bg-white/10 overflow-hidden">
                        <div
                            className="h-full rounded-full bg-accent transition-all duration-700"
                            style={{ width: `${Math.round(progress * 100)}%` }}
                        />
                    </div>
                    <p className="text-xs text-[var(--muted)] mt-2">
                        {STAGE_LABELS[stageKey]} · <span className="tabular-nums">{Math.round(progress * 100)}%</span>
                        {stageKey === "separation" && " · нейросеть работает около 1–4 минут"}
                    </p>
                </div>
            </div>
        );
    }

    if (track.status === "failed") {
        return (
            <div className="card p-8 text-center">
                <h1 className="text-2xl font-bold text-bad">Обработка не удалась</h1>
                <p className="text-[var(--muted)] mt-2 max-w-md mx-auto">{track.error ?? "Неизвестная ошибка"}</p>
                <div className="flex gap-3 justify-center mt-6">
                    <Link href="/" className="btn-ghost px-5 py-2.5 text-sm">
                        К библиотеке
                    </Link>
                    <button className="btn-ghost px-5 py-2.5 text-sm text-bad" onClick={onDelete}>
                        <TrashIcon width={16} height={16} className="inline mr-1 -mt-0.5" />
                        Удалить
                    </button>
                </div>
            </div>
        );
    }

    // ---------------- Готово ----------------
    const rank = track.bestScore !== null ? scoreRank(track.bestScore) : null;

    return (
        <div className="space-y-6">
            {/* Шапка */}
            <div className="card p-6 rise">
                <div className="flex flex-col sm:flex-row sm:items-center gap-4">
                    <div className="flex-1 min-w-0">
                        <div className="flex items-center gap-2 flex-wrap">
                            <h1 className="text-2xl font-bold truncate">{track.title}</h1>
                            {track.mode === "ai" && (
                                <span className="chip bg-accent-soft text-accent border border-accent-line/60">
                  AI-разделение
                </span>
                            )}
                            {track.mode === "dsp" && (
                                <span className="chip bg-white/[0.05] text-[var(--muted)] border border-white/10">
                  DSP
                </span>
                            )}
                        </div>
                        <p className="text-[var(--muted)] mt-1">{track.artist || "неизвестный исполнитель"}</p>
                    </div>
                    <div className="flex items-center gap-5 text-sm">
                        <div>
                            <p className="text-[var(--muted)] text-xs">Длительность</p>
                            <p className="font-semibold">{fmtDuration(track.durationSec)}</p>
                        </div>
                        <div>
                            <p className="text-[var(--muted)] text-xs">Выступлений</p>
                            <p className="font-semibold flex items-center gap-1">
                                <UsersIcon width={14} height={14} />
                                {track.playsCount}
                            </p>
                        </div>
                        {rank && (
                            <div className="text-center">
                                <p className="text-[var(--muted)] text-xs">Лучший счёт</p>
                                <p className="font-black text-lg" style={{ color: rank.color }}>
                                    {fmtScore(track.bestScore!)}
                                    <span className="text-xs ml-1">{rank.label}</span>
                                </p>
                            </div>
                        )}
                    </div>
                </div>

                {track.warning && (
                    <p className="mt-4 text-sm text-accent bg-accent-soft border border-accent-line/50 rounded-xl px-4 py-3">
                        {track.warning}
                    </p>
                )}

                {/* Кнопки действий */}
                <div className="flex flex-wrap items-center gap-3 mt-6">
                    {track.hasLyrics ? (
                        <Link
                            href={`/tracks/${track.id}/sing`}
                            className="btn-primary px-7 py-3.5 text-base inline-flex items-center gap-2"
                        >
                            <MicIcon width={20} height={20} />
                            Петь!
                        </Link>
                    ) : (
                        <span className="inline-flex items-center gap-2 px-7 py-3.5 text-base rounded-[0.9rem] bg-white/[0.04] border border-white/10 text-[var(--muted)] cursor-not-allowed">
              <MicIcon width={20} height={20} />
              Петь — сначала добавьте текст
            </span>
                    )}
                    <Link href={`/tracks/${track.id}/sync`} className="btn-ghost px-5 py-3 text-sm">
                        <MusicIcon width={16} height={16} className="inline mr-1.5 -mt-0.5" />
                        {track.hasLyrics ? "Править синхронизацию" : "Настроить текст песни"}
                    </Link>
                    <button className="btn-ghost px-4 py-3 text-sm text-bad ml-auto" onClick={onDelete}>
                        <TrashIcon width={16} height={16} className="inline mr-1 -mt-0.5" />
                        {confirmDelete ? "Точно удалить?" : "Удалить"}
                    </button>
                </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                {/* Прослушивание дорожек */}
                <div className="card p-6">
                    <h2 className="font-bold mb-4 flex items-center gap-2">
                        <PlayIcon width={16} height={16} className="text-accent" />
                        Прослушивание
                    </h2>
                    <div className="flex gap-2 mb-4 text-sm">
                        {(
                            [
                                ["instrumental", "Минус"],
                                ["vocals", "Вокал"],
                                ["source", "Оригинал"],
                            ] as const
                        ).map(([key, label]) => (
                            <button
                                key={key}
                                onClick={() => setPart(key)}
                                className={`px-3.5 py-1.5 rounded-lg border transition-colors ${
                                    part === key
                                        ? "border-accent-line bg-accent-soft text-white font-semibold"
                                        : "border-white/10 bg-white/[0.03] text-[var(--muted)] hover:bg-white/[0.07]"
                                }`}
                            >
                                {label}
                            </button>
                        ))}
                    </div>
                    <audio ref={audioRef} controls preload="none" className="w-full">
                        <source src={`/api/tracks/${track.id}/audio/${part}`} type="audio/mpeg" />
                        Браузер не поддерживает аудио.
                    </audio>
                    <p className="text-xs text-[var(--muted)] mt-3">
                        Пойте под «Минус». «Вокал» — то, что нейросеть отделила от мелодии (полезно как подсказка).
                    </p>
                </div>

                {/* Текст песни */}
                <div className="card p-6">
                    <h2 className="font-bold mb-4 flex items-center gap-2">
                        <MusicIcon width={16} height={16} className="text-accent" />
                        Текст песни
                    </h2>

                    {track.hasLyrics ? (
                        <div>
                            <p className="text-sm text-[var(--muted)] mb-3">
                                {track.lyrics?.lines.length ?? 0} строк · источник:{" "}
                                {track.lyrics?.source === "lrc"
                                    ? "LRC-файл"
                                    : track.lyrics?.source === "online"
                                        ? "найден автоматически (LRCLIB)"
                                        : "редактор синхронизации"}
                            </p>
                            {/* Пословная синхронизация слов с вокалом */}
                            {track.lyrics?.source !== "word-lrc" && (
                                <div className="mb-3">
                                    {align?.state === "ready" && align.alignment?.ok ? (
                                        <p className="text-xs text-good">
                                            Слова синхронизированы с вокалом: {align.alignment.matched} из{" "}
                                            {align.alignment.total} привязаны к живому пению (
                                            {Math.round((align.alignment.coverage ?? 0) * 100)}%)
                                        </p>
                                    ) : align?.state === "running" ? (
                                        <p className="text-xs text-accent">
                                            Идёт пословное выравнивание по вокалу…
                                            {align.progress ? ` ${Math.round(align.progress * 100)}%` : ""}
                                        </p>
                                    ) : (
                                        <div className="flex items-center gap-2.5 flex-wrap">
                                            <button
                                                className="btn-ghost px-3 py-1.5 text-xs inline-flex items-center gap-1.5"
                                                onClick={() => void runAlign()}
                                            >
                                                <SparkIcon width={14} height={14} className="text-accent" />
                                                {align?.state === "failed"
                                                    ? "Повторить выравнивание слов"
                                                    : "Выровнять слова по вокалу"}
                                            </button>
                                            {align?.state === "failed" && align.message && (
                                                <span className="text-xs text-[var(--muted)]">{align.message}</span>
                                            )}
                                        </div>
                                    )}
                                </div>
                            )}
                            <div className="max-h-44 overflow-y-auto rounded-xl bg-inset border border-white/10 p-4 text-sm leading-relaxed space-y-1">
                                {track.lyrics?.lines.slice(0, 40).map((l, i) => (
                                    <p key={i} className="text-[var(--muted)]">
                    <span className="text-xs text-accent/80 font-mono mr-2 tabular-nums">
                      {Math.floor(l.start / 60)}:{String(Math.floor(l.start % 60)).padStart(2, "0")}
                    </span>
                                        {l.text}
                                    </p>
                                ))}
                            </div>
                        </div>
                    ) : (
                        <div className="space-y-4">
                            {/* Онлайн-поиск текста — идёт сам при открытии трека */}
                            {lyricsSearch.kind === "searching" && (
                                <div className="rounded-xl bg-inset border border-white/10 px-4 py-3 text-sm text-[var(--muted)] flex items-center gap-2">
                                    <SearchIcon width={16} height={16} className="text-accent shrink-0" />
                                    Ищем синхронизированный текст в онлайн-базе LRCLIB…
                                </div>
                            )}
                            {lyricsSearch.kind === "candidates" && (
                                <div className="space-y-2">
                                    <p className="text-sm text-[var(--muted)]">
                                        {lyricsSearch.note ?? "Найденные варианты — нажмите, чтобы применить:"}
                                    </p>
                                    <div className="max-h-56 overflow-y-auto space-y-1.5 pr-1">
                                        {lyricsSearch.results.map((h) => {
                                            const durDiff =
                                                track.durationSec != null && h.duration != null
                                                    ? Math.abs(h.duration - track.durationSec)
                                                    : null;
                                            return (
                                                <button
                                                    key={h.id}
                                                    className="w-full text-left rounded-xl border border-white/10 bg-white/[0.02] hover:border-accent-line hover:bg-accent-soft transition-colors px-4 py-2.5"
                                                    onClick={() => void applyLrcText(h.syncedLyrics)}
                                                >
                                                    <span className="text-sm font-semibold">{h.trackName}</span>
                                                    <span className="text-sm text-[var(--muted)]"> — {h.artistName}</span>
                                                    {h.duration != null && (
                                                        <span
                                                            className={`text-xs ml-2 tabular-nums ${
                                                                durDiff !== null && durDiff > 5 ? "text-accent" : "text-[var(--muted)]"
                                                            }`}
                                                        >
                                                            {fmtDuration(h.duration)}
                                                            {durDiff !== null && durDiff > 5 ? " · длительность отличается" : ""}
                                                        </span>
                                                    )}
                                                </button>
                                            );
                                        })}
                                    </div>
                                </div>
                            )}
                            {lyricsSearch.kind === "empty" && (
                                <p className="text-sm text-accent bg-accent-soft border border-accent-line/50 rounded-xl px-4 py-3">
                                    В онлайн-базе текст не нашёлся — загрузите .lrc или настройте вручную в редакторе.
                                </p>
                            )}
                            {lyricsSearch.kind === "error" && (
                                <p className="text-sm text-accent bg-accent-soft border border-accent-line/50 rounded-xl px-4 py-3">
                                    {lyricsSearch.message}
                                </p>
                            )}
                            <div>
                                <button
                                    className="btn-ghost px-4 py-2.5 text-sm"
                                    onClick={() => void runLyricsSearch(false)}
                                    disabled={lyricsSearch.kind === "searching" || savingLyrics}
                                >
                                    <SearchIcon width={16} height={16} className="inline mr-1.5 -mt-0.5" />
                                    {lyricsSearch.kind === "searching" ? "Идёт поиск…" : "Искать текст онлайн"}
                                </button>
                            </div>
                            <div className="relative">
                                <div className="absolute inset-x-0 top-1/2 h-px bg-white/10" />
                                <span className="relative bg-surface px-3 text-xs text-[var(--muted)]">или вручную</span>
                            </div>
                            <p className="text-sm text-[var(--muted)]">
                                Для караоке нужен текст с таймингами. Запасные пути:
                            </p>
                            <label className="block">
                                <span className="text-sm font-semibold">1. Загрузить готовый .lrc</span>
                                <input
                                    type="file"
                                    accept=".lrc,.txt"
                                    className="mt-2 block w-full text-sm rounded-xl border border-white/15 bg-inset file:mr-3 file:py-2 file:px-4 file:rounded-lg file:border-0 file:bg-accent-soft file:text-accent cursor-pointer"
                                    onChange={(e) => {
                                        const f = e.target.files?.[0];
                                        if (f) onLrcFile(f);
                                    }}
                                />
                                <span className="text-xs text-[var(--muted)] block mt-1">
                  Файл с метками вида [01:23.45] — их делают в редакторах текста песен
                </span>
                            </label>
                            <div className="relative">
                                <div className="absolute inset-x-0 top-1/2 h-px bg-white/10" />
                                <span className="relative bg-surface px-3 text-xs text-[var(--muted)]">или</span>
                            </div>
                            <div>
                                <span className="text-sm font-semibold">2. Вставить текст и синхронизировать в редакторе</span>
                                <textarea
                                    className="input w-full mt-2 h-24 resize-none text-sm"
                                    placeholder={"Слово за словом, строка за строкой…\nВставьте здесь текст песни"}
                                    value={lyricsText}
                                    onChange={(e) => setLyricsText(e.target.value)}
                                />
                                <button className="btn-primary px-5 py-2.5 text-sm mt-2" onClick={onPasteText}>
                                    Открыть редактор синхронизации
                                </button>
                            </div>
                        </div>
                    )}
                    {lrcError && (
                        <p className="text-sm text-bad bg-bad/10 border border-bad/30 rounded-xl px-4 py-3 mt-3">{lrcError}</p>
                    )}
                    {savingLyrics && <p className="text-sm text-voice mt-3">Сохранение…</p>}
                </div>
            </div>

            {/* Результаты */}
            {track.scores.length > 0 && (
                <div className="card p-6">
                    <h2 className="font-bold mb-4 flex items-center gap-2">
                        <UsersIcon width={16} height={16} className="text-accent" />
                        Лучшие выступления
                    </h2>
                    <table className="w-full text-sm">
                        <thead>
                        <tr className="text-left text-[var(--muted)] text-xs">
                            <th className="pb-2 font-medium">#</th>
                            <th className="pb-2 font-medium">Имя</th>
                            <th className="pb-2 font-medium text-right">Счёт</th>
                            <th className="pb-2 font-medium text-right">Точность</th>
                            <th className="pb-2 font-medium text-right">Серия</th>
                            <th className="pb-2 font-medium text-right">Когда</th>
                        </tr>
                        </thead>
                        <tbody>
                        {track.scores.map((s) => {
                            const r = scoreRank(s.score);
                            return (
                                <tr key={s.id} className="border-t border-white/[0.07]">
                                    <td className="py-2.5 font-bold" style={{ color: r.color }}>
                                        {r.label}
                                    </td>
                                    <td className="py-2.5">{s.player}</td>
                                    <td className="py-2.5 text-right font-bold tabular-nums">{fmtScore(s.score)}</td>
                                    <td className="py-2.5 text-right tabular-nums text-[var(--muted)]">{s.accuracy}%</td>
                                    <td className="py-2.5 text-right tabular-nums text-[var(--muted)]">×{s.maxCombo}</td>
                                    <td className="py-2.5 text-right text-[var(--muted)]">{fmtDate(s.createdAt)}</td>
                                </tr>
                            );
                        })}
                        </tbody>
                    </table>
                </div>
            )}
        </div>
    );
}