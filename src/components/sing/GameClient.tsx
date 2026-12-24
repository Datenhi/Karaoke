"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import type { AlignState, AlignedLine, KaraokeLine, PitchContour } from "@/lib/types";
import { midiToNoteName } from "@/lib/types";
import { contourIndex, evaluateWord, medianMidiInRange, type UserFrame } from "@/lib/karaoke";
import { YinPitchDetector } from "@/lib/pitch";
import { alignLinesToVocals } from "@/lib/vocalAlign";
import { fmtScore, scoreRank } from "@/lib/format";
import { MicIcon, PlayIcon, SparkIcon, TimerIcon } from "@/components/icons";
import PitchRoll, { type PitchRollHandle } from "./PitchRoll";

type Phase = "prep" | "singing" | "finished";
type MicState = "idle" | "requesting" | "ok" | "denied";
type GradeKind = "perfect" | "good" | "ok" | "bad" | "missed" | "free";

const KIND_LABELS: Record<GradeKind, string> = {
    perfect: "Идеально",
    good: "Отлично",
    ok: "Неплохо",
    bad: "Мимо ноты",
    missed: "Пропущено",
    free: "Свободно",
};

export default function GameClient({
                                       trackId,
                                       title,
                                       artist,
                                       lines,
                                       durationSec,
                                       alignWords,
                                   }: {
    trackId: string;
    title: string;
    artist: string;
    lines: KaraokeLine[];
    durationSec: number;
    /** Выравнивать слова по реальному вокалу (не для файлов с пословными метками) */
    alignWords?: boolean;
}) {
    const [phase, setPhase] = useState<Phase>("prep");
    const [micState, setMicState] = useState<MicState>("idle");
    const [contour, setContour] = useState<PitchContour | null>(null);
    const [pitchLoaded, setPitchLoaded] = useState(false);
    const [align, setAlign] = useState<AlignState>({ state: "none" });
    const [alignSkipped, setAlignSkipped] = useState(false);
    const [alignWaitOver, setAlignWaitOver] = useState(false);
    const [curLineIdx, setCurLineIdx] = useState(0);
    const [score, setScore] = useState(0);
    const [combo, setCombo] = useState(0);
    const [maxCombo, setMaxCombo] = useState(0);
    const [accuracy, setAccuracy] = useState(0);
    const [guideOn, setGuideOn] = useState(false);
    const [volume, setVolume] = useState(0.9);
    const [results, setResults] = useState<{
        score: number;
        accuracy: number;
        counts: Record<string, number>;
        maxCombo: number;
        scored: boolean;
    } | null>(null);
    const [playerName, setPlayerName] = useState("");
    const [saved, setSaved] = useState(false);

    // ---------- refs ----------
    const audioRef = useRef<HTMLAudioElement>(null);
    const guideRef = useRef<HTMLAudioElement>(null);
    const rollRef = useRef<PitchRollHandle>(null);
    const countdownRef = useRef<HTMLDivElement>(null);
    const gaugeNeedleRef = useRef<HTMLDivElement>(null);
    const gaugeLabelRef = useRef<HTMLDivElement>(null);
    const micDotRef = useRef<HTMLDivElement>(null);

    const ctxRef = useRef<AudioContext | null>(null);
    const analyserRef = useRef<AnalyserNode | null>(null);
    const micStreamRef = useRef<MediaStream | null>(null);
    const detectorRef = useRef<YinPitchDetector | null>(null);
    const micBufRef = useRef<Float32Array<ArrayBuffer> | null>(null);

    const contourRef = useRef<PitchContour | null>(null);
    const userFramesRef = useRef<UserFrame[]>([]);
    const wordScoresRef = useRef<number[]>([]);
    const wordKindsRef = useRef<GradeKind[]>([]);
    const comboRef = useRef(0);
    const gradePtrRef = useRef({ li: 0, wi: 0 });
    const rafRef = useRef(0);
    const lastBeepRef = useRef(-1);
    const lastMicTimeRef = useRef(-1);
    const wordElsRef = useRef<Map<string, HTMLSpanElement>>(new Map());
    const finishHandledRef = useRef(false);
    const curLineRef = useRef(0);
    const finishRef = useRef<() => void>(() => {});
    const micStateRef = useRef<MicState>("idle");
    const loopRef = useRef<() => void>(() => {});

    const firstStartRaw = lines.length ? lines[0].start : 3;

    // ---------- загрузка пословного выравнивания по вокалу ----------
    // Сервер распознаёт вокал (whisper) и привязывает каждое слово текста
    // к реальному моменту пения — это точнее любой эвристики раскладки.
    useEffect(() => {
        let alive = true;
        let timer: ReturnType<typeof setTimeout> | null = null;
        const stop = () => {
            if (timer) clearTimeout(timer);
            timer = null;
        };
        const tick = async () => {
            try {
                const r = await fetch(`/api/tracks/${trackId}/align`, { cache: "no-store" });
                if (!r.ok) {
                    stop();
                    return;
                }
                const d = (await r.json()) as AlignState;
                if (!alive) return;
                setAlign(d);
                if (d.state === "running") {
                    timer = setTimeout(tick, 2000);
                } else {
                    stop();
                }
            } catch {
                stop();
            }
        };
        void tick();
        return () => {
            alive = false;
            stop();
        };
    }, [trackId]);

    // не ждём выравнивание бесконечно — через 25 с даём начать без него
    useEffect(() => {
        if (align.state !== "running" || alignSkipped) return;
        const t = setTimeout(() => setAlignWaitOver(true), 25_000);
        return () => clearTimeout(t);
    }, [align.state, alignSkipped]);

    /** Выровненные строки валидны, только если текст не менялся */
    const alignedLines = useMemo<KaraokeLine[] | null>(() => {
        if (alignWords === false) return null;
        if (align.state !== "ready" || !align.alignment?.ok || !align.alignment.lines) return null;
        const a = align.alignment.lines as AlignedLine[];
        if (a.length !== lines.length) return null; // текст обновили — выравнивание устарело
        const out: KaraokeLine[] = [];
        for (let i = 0; i < lines.length; i++) {
            const toks = lines[i].text.split(/\s+/).filter(Boolean);
            if ((a[i]?.words?.length ?? 0) !== toks.length) return null;
            out.push({
                text: lines[i].text,
                start: a[i].start,
                end: a[i].end,
                words: a[i].words.map((w) => ({ text: w.text, start: w.start, end: w.end })),
            });
        }
        return out;
    }, [align, lines, alignWords]);

    // Тайминги слов: 1) пословное выравнивание по вокалу (whisper);
    // 2) эвристика по контуру мелодии (pitch.json); 3) равномерная раскладка.
    // Файлы с ручными пословными метками (word-lrc) не трогаем.
    // «Замораживаем» тайминги на время выступления: если выравнивание по вокалу
    // придёт ПОСЛЕ нажатия «Начать», слова не должны прыгать под пользователем.
    const frozenLinesRef = useRef<KaraokeLine[]>([]);
    const gameLines = useMemo(() => {
        if (phase === "prep") {
            if (alignedLines) return alignedLines;
            if (contour && alignWords !== false) return alignLinesToVocals(lines, contour);
            return lines;
        }
        return frozenLinesRef.current;
    }, [alignedLines, lines, contour, alignWords, phase]);

    const firstStart = gameLines.length ? gameLines[0].start : firstStartRaw;
    const lastEnd = gameLines.length ? gameLines[gameLines.length - 1].end : durationSec;

    // ---------- загрузка контура мелодии ----------
    useEffect(() => {
        let alive = true;
        fetch(`/api/tracks/${trackId}/pitch`)
            .then((r) => (r.ok ? r.json() : Promise.reject(new Error("no pitch"))))
            .then((c: PitchContour) => {
                if (!alive) return;
                contourRef.current = c;
                setContour(c);
            })
            .catch(() => {
                if (alive) {
                    contourRef.current = null;
                    setContour(null);
                }
            })
            .finally(() => {
                if (alive) setPitchLoaded(true);
            });
        const timer = setTimeout(() => {
            if (alive) setPitchLoaded(true); // страховка: не блокируем старт навсегда
        }, 4000);
        return () => {
            alive = false;
            clearTimeout(timer);
        };
    }, [trackId]);

    // ---------- инициализация микрофона ----------
    const initMic = useCallback(async () => {
        if (micStateRef.current === "ok") return true;
        setMicState("requesting");
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
            });
            micStreamRef.current = stream;
            const ctx = new AudioContext();
            await ctx.resume();
            const source = ctx.createMediaStreamSource(stream);
            const analyser = ctx.createAnalyser();
            analyser.fftSize = 2048;
            source.connect(analyser);
            ctxRef.current = ctx;
            analyserRef.current = analyser;
            detectorRef.current = new YinPitchDetector(ctx.sampleRate, 2048, 0.15, 70, 900);
            micBufRef.current = new Float32Array(analyser.fftSize);
            micStateRef.current = "ok";
            setMicState("ok");
            return true;
        } catch {
            micStateRef.current = "denied";
            setMicState("denied");
            return false;
        }
    }, []);

    // ---------- бип отсчёта ----------
    const beep = useCallback((freq: number, dur = 0.12) => {
        try {
            const ctx = ctxRef.current;
            if (!ctx) return;
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.frequency.value = freq;
            osc.type = "sine";
            gain.gain.setValueAtTime(0.15, ctx.currentTime);
            gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + dur);
            osc.connect(gain).connect(ctx.destination);
            osc.start();
            osc.stop(ctx.currentTime + dur);
        } catch {
            /* не критично */
        }
    }, []);

    /** Состояние подсветки каждого слова ТЕКУЩЕЙ строки на текущем кадре:
     *  progress 0..1 (заливка), active (слово поётся), kind — итоговая оценка.
     *  Хранится в ref и применяется единым источником правды в DOM на каждом
     *  кадре — никакого накопления классов между строками. */
    const wordFxRef = useRef<{
        lineIdx: number;
        words: { progress: number; active: boolean; kind: GradeKind | null }[];
    }>({ lineIdx: -1, words: [] });

    const applyWordFx = useCallback(() => {
        const fx = wordFxRef.current;
        for (let wi = 0; wi < fx.words.length; wi++) {
            const el = wordElsRef.current.get(`${fx.lineIdx}:${wi}`);
            if (!el) continue;
            const fill = el.querySelector<HTMLElement>(".word-fill");
            if (fill) fill.style.width = `${fx.words[wi].progress * 100}%`;
            el.classList.toggle("active", fx.words[wi].active);
            const kind = fx.words[wi].kind;
            // перезаписываем все done-классы каждый кадр — состояние не протекает
            el.classList.remove("done-perfect", "done-good", "done-ok", "done-bad", "done-missed", "done-free");
            if (kind) el.classList.add(`done-${kind}`);
        }
    }, []);

    // ---------- оценка слова ----------
    const gradeWord = useCallback(
        (li: number, wi: number) => {
            const w = gameLines[li]?.words[wi];
            if (!w) return;
            const c = contourRef.current;
            const refMidi = c && c.t.length > 0 ? medianMidiInRange(c, w.start, w.end) : null;
            const frames = userFramesRef.current.filter((f) => f.t >= w.start - 0.18 && f.t <= w.end + 0.25);
            const ev = evaluateWord(refMidi, frames, w.end - w.start);
            wordScoresRef.current.push(ev.score);
            wordKindsRef.current.push(ev.kind);

            if (ev.score >= 70) comboRef.current += 1;
            else comboRef.current = 0;
            setMaxCombo((m) => Math.max(m, comboRef.current));

            // итоговая оценка слова — в состояние кадра (применится в applyWordFx)
            const fx = wordFxRef.current;
            if (fx.lineIdx === li) {
                fx.words[wi] = { ...(fx.words[wi] ?? { progress: 1, active: false }), kind: ev.kind };
                applyWordFx();
            }
        },
        [gameLines, applyWordFx],
    );

    // ---------- главный цикл ----------
    const loop = useCallback(() => {
        const audio = audioRef.current;
        if (!audio || finishHandledRef.current) return;
        const t = audio.currentTime;
        const first = gameLines[0];

        // отсчёт 3-2-1 перед первой строкой
        const cd = countdownRef.current;
        if (cd) {
            if (first && t < first.start) {
                const num = Math.ceil(first.start - t);
                cd.style.display = "flex";
                if (num !== lastBeepRef.current && num >= 1 && num <= 3) {
                    lastBeepRef.current = num;
                    beep(num > 1 ? 740 : 1180, num > 1 ? 0.1 : 0.22);
                }
                const numEl = cd.querySelector<HTMLElement>(".countdown-num");
                if (numEl && numEl.textContent !== String(num)) {
                    numEl.textContent = String(num);
                    numEl.style.animation = "none";
                    void numEl.offsetWidth;
                    numEl.style.animation = "";
                }
            } else {
                cd.style.display = "none";
            }
        }

        // активная строка
        let li = 0;
        for (let i = 0; i < gameLines.length; i++) {
            if (gameLines[i].start <= t + 0.25) li = i;
        }
        if (li !== curLineRef.current) {
            curLineRef.current = li;
            setCurLineIdx(li);
        }

        // состояние подсветки слов текущей строки (единый источник правды)
        const cur = gameLines[li];
        const fx = wordFxRef.current;
        if (cur) {
            if (fx.lineIdx !== li) {
                // новая строка — сбрасываем состояние: слова снова серые,
                // заливка с нуля. Никаких «уже пройденных» слов до их времени.
                fx.lineIdx = li;
                fx.words = cur.words.map(() => ({ progress: 0, active: false, kind: null }));
            }
            if (fx.words.length !== cur.words.length) {
                fx.words = cur.words.map((_, wi) => fx.words[wi] ?? { progress: 0, active: false, kind: null });
            }
            for (let wi = 0; wi < cur.words.length; wi++) {
                const w = cur.words[wi];
                const s = fx.words[wi];
                const p = Math.max(0, Math.min(1, (t - w.start) / Math.max(0.05, w.end - w.start)));
                s.progress = s.kind ? 1 : p;
                s.active = !s.kind && t >= w.start && t < w.end;
            }
            applyWordFx();
        }

        // оценка слов, чьё время вышло
        const ptr = gradePtrRef.current;
        while (ptr.li < gameLines.length) {
            const line = gameLines[ptr.li];
            if (ptr.wi < line.words.length) {
                const w = line.words[ptr.wi];
                if (t >= w.end + 0.1) {
                    gradeWord(ptr.li, ptr.wi);
                    ptr.wi++;
                } else break;
            } else {
                ptr.li++;
                ptr.wi = 0;
            }
        }
        // обновление счёта
        if (wordScoresRef.current.length > 0) {
            const scores = wordScoresRef.current;
            const avg = scores.reduce((a, b) => a + b, 0) / scores.length;
            setScore(Math.round(avg * 100));
            setAccuracy(Math.round(avg));
            setCombo(comboRef.current);
        }

        // анализ микрофона (не чаще ~35 мс)
        const analyser = analyserRef.current;
        const detector = detectorRef.current;
        const buf = micBufRef.current;
        if (analyser && detector && buf && t - lastMicTimeRef.current >= 0.035 && !audio.paused) {
            lastMicTimeRef.current = t;
            analyser.getFloatTimeDomainData(buf);
            const { freq, clarity } = detector.detect(buf);
            const midi = freq !== null && clarity < 0.5 ? 69 + 12 * Math.log2(freq / 440) : null;
            userFramesRef.current.push({ t, midi });
            if (userFramesRef.current.length > 12000) userFramesRef.current.splice(0, 4000);

            if (micDotRef.current) {
                micDotRef.current.style.opacity = midi !== null ? "1" : "0.35";
            }

            // датчик ноты: цель vs пользователь
            const gauge = gaugeNeedleRef.current;
            const label = gaugeLabelRef.current;
            if (gauge && label) {
                const c = contourRef.current;
                let target: number | null = null;
                if (c && c.t.length > 0) {
                    const idx = contourIndex(c, t);
                    if (idx >= 0 && Math.abs(c.t[idx] - t) < 0.12) target = c.midi[idx];
                }
                if (target !== null && midi !== null) {
                    let d = midi - target;
                    d = ((d % 12) + 12) % 12;
                    if (d > 6) d -= 12;
                    gauge.style.left = `${50 + (d / 7) * 46}%`;
                    gauge.style.background = Math.abs(d) <= 0.8 ? "#7ed99a" : Math.abs(d) <= 2 ? "#f0b429" : "#f2705f";
                    label.textContent = `цель: ${midiToNoteName(target)} · вы: ${midiToNoteName(midi)} (${d >= 0 ? "+" : ""}${d.toFixed(1)} пт)`;
                } else if (target !== null) {
                    gauge.style.left = "50%";
                    gauge.style.background = "rgba(255,255,255,0.4)";
                    label.textContent = `цель: ${midiToNoteName(target)} · не слышу голос`;
                } else {
                    gauge.style.left = "50%";
                    gauge.style.background = "rgba(255,255,255,0.25)";
                    label.textContent = "инструментал — пойте смело";
                }
            }
        }

        // пиано-ролл
        rollRef.current?.draw(t, userFramesRef.current);

        // синхронизация подсказки голосом
        const guide = guideRef.current;
        if (guide && !guide.paused && Math.abs(guide.currentTime - t) > 0.2) {
            guide.currentTime = t;
        }

        // конец песни
        if ((gameLines.length > 0 && t > lastEnd + 0.35) || audio.ended) {
            finishRef.current();
            return;
        }

        rafRef.current = requestAnimationFrame(() => loopRef.current());
    }, [gameLines, lastEnd, gradeWord, beep]);

    // актуальная ссылка на цикл — исключает самоссылку до объявления
    useEffect(() => {
        loopRef.current = loop;
    }, [loop]);

    // ---------- завершение ----------
    const finish = useCallback(() => {
        if (finishHandledRef.current) return;
        finishHandledRef.current = true;
        cancelAnimationFrame(rafRef.current);
        audioRef.current?.pause();
        guideRef.current?.pause();
        micStreamRef.current?.getTracks().forEach((tr) => tr.stop());
        const c = ctxRef.current;
        if (c && c.state !== "closed") void c.close();

        // неоценённые слова считаем пропущенными
        const ptr = gradePtrRef.current;
        while (ptr.li < gameLines.length) {
            if (ptr.wi < gameLines[ptr.li].words.length) {
                gradeWord(ptr.li, ptr.wi);
                ptr.wi++;
            } else {
                ptr.li++;
                ptr.wi = 0;
            }
        }

        const scores = wordScoresRef.current;
        const counts: Record<string, number> = {};
        for (const k of wordKindsRef.current) counts[k] = (counts[k] ?? 0) + 1;
        const avg = scores.length ? scores.reduce((a, b) => a + b, 0) / scores.length : 0;
        let mc = 0;
        let run = 0;
        for (const s of scores) {
            if (s >= 70) {
                run += 1;
                mc = Math.max(mc, run);
            } else run = 0;
        }
        setMaxCombo((prev) => Math.max(prev, mc));
        setResults({
            score: Math.round(avg * 100),
            accuracy: Math.round(avg),
            counts,
            maxCombo: Math.max(maxCombo, mc),
            scored: micStateRef.current === "ok",
        });
        setPlayerName(localStorage.getItem("karaoke:player") ?? "");
        setPhase("finished");
    }, [gameLines, gradeWord, maxCombo]);

    useEffect(() => {
        finishRef.current = finish;
    }, [finish]);

    // ---------- старт ----------
    const start = useCallback(async () => {
        const audio = audioRef.current;
        if (!audio) return;
        await initMic(); // не критично, если не дали
        const t0 = Math.max(0, firstStart - 3);
        audio.currentTime = t0;
        audio.volume = volume;
        const guide = guideRef.current;
        if (guide) {
            guide.currentTime = t0;
            guide.volume = 0.24;
        }
        try {
            await audio.play();
            if (guideOn && guide) void guide.play();
        } catch {
            return;
        }
        finishHandledRef.current = false;
        // фиксируем тайминги слов на всё выступление — позднее выравнивание
        // по вокалу не должно сдвигать слова под уже поющимся текстом
        frozenLinesRef.current = gameLines;
        wordFxRef.current = { lineIdx: -1, words: [] };
        setPhase("singing");
        rafRef.current = requestAnimationFrame(() => loopRef.current());
    }, [initMic, firstStart, volume, guideOn, gameLines]);

    // очистка при размонтировании
    useEffect(() => {
        return () => {
            cancelAnimationFrame(rafRef.current);
            micStreamRef.current?.getTracks().forEach((tr) => tr.stop());
            const c = ctxRef.current;
            if (c && c.state !== "closed") void c.close();
        };
    }, []);

    const saveResult = useCallback(async () => {
        if (!results) return;
        localStorage.setItem("karaoke:player", playerName);
        try {
            await fetch(`/api/tracks/${trackId}/scores`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    player: playerName || "Гость",
                    score: results.score,
                    accuracy: results.accuracy,
                    maxCombo: results.maxCombo,
                }),
            });
            setSaved(true);
        } catch {
            /* не сохранится — не страшно */
        }
    }, [results, playerName, trackId]);

    const micStatus = useMemo(() => {
        switch (micState) {
            case "ok":
                return { text: "микрофон активен", color: "text-good" };
            case "requesting":
                return { text: "запрашиваем микрофон…", color: "text-accent" };
            case "denied":
                return { text: "микрофон недоступен — без оценки", color: "text-bad" };
            default:
                return { text: "микрофон включится при старте", color: "text-[var(--muted)]" };
        }
    }, [micState]);

    const rank = results ? scoreRank(results.score) : null;
    const curLine = gameLines[curLineIdx] ?? null;
    const prevLine = curLineIdx > 0 ? gameLines[curLineIdx - 1] : null;
    const nextLine = curLineIdx + 1 < gameLines.length ? gameLines[curLineIdx + 1] : null;

    return (
        <div className="select-none">
            {/* Аудио */}
            <audio ref={audioRef} preload="auto" src={`/api/tracks/${trackId}/audio/instrumental`} />
            <audio ref={guideRef} preload="auto" src={`/api/tracks/${trackId}/audio/vocals`} muted={!guideOn} />

            {phase === "prep" && (
                <div className="card p-8 text-center rise max-w-xl mx-auto mt-6">
                    <div className="w-16 h-16 mx-auto rounded-2xl bg-accent flex items-center justify-center text-accent-ink mb-4">
                        <MicIcon width={30} height={30} />
                    </div>
                    <h1 className="text-2xl font-bold">{title}</h1>
                    <p className="text-[var(--muted)]">{artist || "неизвестный исполнитель"}</p>

                    <div className="mt-6 text-left space-y-2.5 text-sm">
                        <p className="flex items-start gap-2.5 text-[var(--muted)]">
                            <TimerIcon width={17} height={17} className="text-accent mt-0.5 shrink-0" />
                            После старта заиграет минус и появится отсчёт 3-2-1
                        </p>
                        <p className="flex items-start gap-2.5 text-[var(--muted)]">
                            <SparkIcon width={17} height={17} className="text-accent mt-0.5 shrink-0" />
                            Текст будет заполняться золотом — задавайте ритм по заливке
                        </p>
                        <p className="flex items-start gap-2.5 text-[var(--muted)]">
                            <MicIcon width={17} height={17} className="text-accent mt-0.5 shrink-0" />
                            Пойте в микрофон: янтарные блоки — мелодия, голубая линия — ваш голос
                        </p>
                    </div>

                    <p className={`text-xs mt-5 ${micStatus.color}`}>{micStatus.text}</p>
                    {micState === "denied" && (
                        <p className="text-xs text-[var(--muted)] mt-1">
                            Можно петь без оценки — заливка текста и отсчёт всё равно будут работать
                        </p>
                    )}

                    <label className="flex items-center gap-2.5 text-sm mt-5 justify-center cursor-pointer">
                        <input
                            type="checkbox"
                            checked={guideOn}
                            onChange={(e) => setGuideOn(e.target.checked)}
                            className="accent-accent w-4 h-4"
                        />
                        Подсказка: тихий оригинальный вокал на фоне
                    </label>

                    <div className="flex items-center gap-3 mt-4 max-w-[240px] mx-auto">
                        <span className="text-xs text-[var(--muted)]">Громкость</span>
                        <input
                            type="range"
                            min={0}
                            max={1}
                            step={0.05}
                            value={volume}
                            onChange={(e) => {
                                const v = parseFloat(e.target.value);
                                setVolume(v);
                                if (audioRef.current) audioRef.current.volume = v;
                            }}
                            className="flex-1 accent-accent"
                        />
                    </div>

                    {align.state === "running" && !alignSkipped && (
                        <p className="text-xs text-accent mt-4">
                            {align.message ?? "Выравниваем слова по реальному вокалу…"}
                            {align.progress ? ` ${Math.round(align.progress * 100)}%` : ""}
                        </p>
                    )}
                    {alignedLines && (
                        <p className="text-xs text-good mt-4">
                            Слова привязаны к вокалу: {align.alignment?.matched} из {align.alignment?.total}{" "}
                            ({Math.round((align.alignment?.coverage ?? 0) * 100)}%)
                        </p>
                    )}
                    {align.state === "failed" && alignWords !== false && (
                        <p className="text-xs text-[var(--muted)] mt-4">
                            {align.message ?? "Пословное выравнивание недоступно"} — используем разметку по контуру мелодии
                        </p>
                    )}

                    <button
                        className="btn-primary w-full mt-6 py-4 text-lg inline-flex items-center justify-center gap-2"
                        onClick={start}
                        disabled={!pitchLoaded || (align.state === "running" && !alignSkipped && !alignWaitOver)}
                    >
                        <PlayIcon width={20} height={20} />
                        {!pitchLoaded
                            ? "Сверяем текст с вокалом…"
                            : align.state === "running" && !alignSkipped
                                ? "Выравниваем слова по вокалу…"
                                : "Начать выступление"}
                    </button>
                    {align.state === "running" && !alignSkipped && alignWaitOver && (
                        <button
                            className="btn-ghost w-full mt-2 py-2 text-sm"
                            onClick={() => setAlignSkipped(true)}
                        >
                            Начать без выравнивания
                        </button>
                    )}
                </div>
            )}

            {phase !== "prep" && (
                <div>
                    {/* Верхняя панель */}
                    <div className="flex items-center gap-4 flex-wrap">
                        <button
                            className="btn-ghost px-3.5 py-2 text-xs"
                            onClick={() => {
                                audioRef.current?.pause();
                                finishRef.current();
                            }}
                        >
                            Стоп
                        </button>
                        <div className="flex-1 min-w-0">
                            <p className="font-bold truncate">{title}</p>
                            <p className="text-xs text-[var(--muted)] truncate">{artist}</p>
                        </div>
                        {phase === "singing" && (
                            <>
                                <div className="text-center px-3">
                                    <p className="text-[10px] uppercase tracking-wider text-[var(--muted)]">счёт</p>
                                    <p className="text-xl font-bold tabular-nums text-accent leading-none">{fmtScore(score)}</p>
                                </div>
                                <div className="text-center px-3">
                                    <p className="text-[10px] uppercase tracking-wider text-[var(--muted)]">серия</p>
                                    <p className="text-xl font-bold tabular-nums leading-none">×{combo}</p>
                                </div>
                                <div className="text-center px-3">
                                    <p className="text-[10px] uppercase tracking-wider text-[var(--muted)]">точность</p>
                                    <p className="text-xl font-bold tabular-nums leading-none">{accuracy}%</p>
                                </div>
                                <div ref={micDotRef} className="w-2.5 h-2.5 rounded-full bg-good pulse-dot" title={micStatus.text} />
                            </>
                        )}
                    </div>

                    {/* Нотная дорожка. wordMask: опорные ноты — только там, где
                        поют слова текущей строки (анти-«фантомы» на проигрышах) */}
                    <div className="card mt-4 h-32 sm:h-36 p-2">
                        <PitchRoll
                            ref={rollRef}
                            contour={contour}
                            lineStart={curLine?.start ?? 0}
                            lineEnd={curLine?.end ?? 4}
                            wordMask={curLine?.words?.length ? curLine.words : null}
                        />
                    </div>

                    {/* Текст — сцена под софитом */}
                    <div className="stage-glow mt-6 min-h-[210px] sm:min-h-[230px] flex flex-col justify-center items-center gap-4 text-center rounded-2xl">
                        {prevLine && <p className="text-base sm:text-lg text-[var(--muted)] opacity-50 leading-snug">{prevLine.text}</p>}
                        <div key={curLineIdx} className="karaoke-line text-3xl sm:text-5xl font-bold leading-tight w-full">
                            {(curLine?.words ?? []).map((w, wi) => (
                                <span
                                    key={`${curLineIdx}:${wi}`}
                                    ref={(el) => {
                                        if (el) wordElsRef.current.set(`${curLineIdx}:${wi}`, el);
                                        else wordElsRef.current.delete(`${curLineIdx}:${wi}`);
                                    }}
                                    className="word"
                                >
                                    {w.text}
                                    <span className="word-fill">{w.text}</span>
                                </span>
                            ))}
                            {!curLine && <span className="text-[var(--muted)]">музыка…</span>}
                        </div>
                        {nextLine && <p className="text-base sm:text-lg text-[var(--muted)] opacity-50 leading-snug">{nextLine.text}</p>}
                    </div>

                    {/* Датчик ноты */}
                    <div className="mt-6 max-w-md mx-auto">
                        <div className="relative h-3 rounded-full bg-white/10 overflow-hidden">
                            <div className="absolute left-1/2 top-0 bottom-0 w-px bg-white/30" />
                            <div
                                ref={gaugeNeedleRef}
                                className="absolute top-0 bottom-0 w-1.5 rounded-full transition-[left] duration-75"
                                style={{ left: "50%", background: "rgba(255,255,255,0.4)" }}
                            />
                        </div>
                        <div ref={gaugeLabelRef} className="text-center text-xs text-[var(--muted)] mt-2 h-4">
                            прислушиваюсь к микрофону…
                        </div>
                    </div>
                </div>
            )}

            {/* Отсчёт */}
            <div
                ref={countdownRef}
                className="fixed inset-0 z-40 items-center justify-center pointer-events-none"
                style={{ display: "none" }}
            >
                <div className="absolute inset-0 bg-black/60" />
                <div className="relative text-center">
                    <p className="text-[var(--muted)] uppercase tracking-widest text-sm mb-3">приготовьтесь петь</p>
                    <p className="countdown-num text-[9rem] sm:text-[12rem] font-bold leading-none text-accent">3</p>
                </div>
            </div>

            {/* Результаты */}
            {phase === "finished" && results && (
                <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-[#171310]/92 backdrop-blur-md">
                    <div className="card p-8 w-full max-w-lg rise">
                        <div className="text-center">
                            <p className="text-xs uppercase tracking-widest text-[var(--muted)]">результат</p>
                            <p className="text-6xl font-bold mt-2 tabular-nums" style={{ color: rank?.color }}>
                                {fmtScore(results.score)}
                            </p>
                            <p className="font-bold text-xl" style={{ color: rank?.color }}>
                                ранг {rank?.label}
                            </p>
                            <p className="text-sm text-[var(--muted)] mt-1">
                                точность {results.accuracy}% · лучшая серия ×{results.maxCombo}
                            </p>
                        </div>

                        <div className="flex flex-wrap justify-center gap-2 mt-6 text-center">
                            {(Object.keys(KIND_LABELS) as GradeKind[])
                                .filter((k) => (results.counts[k] ?? 0) > 0)
                                .map((k) => (
                                    <div key={k} className="rounded-xl bg-inset border border-white/10 py-2.5 min-w-[92px] px-2">
                                        <p className="text-lg font-bold tabular-nums">{results.counts[k]}</p>
                                        <p className="text-[10px] text-[var(--muted)] leading-tight">{KIND_LABELS[k]}</p>
                                    </div>
                                ))}
                        </div>

                        {!results.scored && (
                            <p className="text-xs text-accent mt-4 text-center">
                                Микрофон не работал — счёт формальный. Разрешите доступ к микрофону для честной оценки.
                            </p>
                        )}

                        {!saved ? (
                            <div className="flex gap-2 mt-6">
                                <input
                                    className="input flex-1"
                                    placeholder="Ваше имя для таблицы результатов"
                                    value={playerName}
                                    onChange={(e) => setPlayerName(e.target.value)}
                                    maxLength={40}
                                />
                                <button className="btn-primary px-5 text-sm" onClick={saveResult}>
                                    Сохранить
                                </button>
                            </div>
                        ) : (
                            <p className="text-sm text-good mt-6 text-center">Результат сохранён</p>
                        )}

                        <div className="flex gap-3 mt-4">
                            <button
                                className="btn-primary flex-1 py-3"
                                onClick={() => {
                                    audioRef.current?.pause();
                                    window.location.reload();
                                }}
                            >
                                Спеть ещё раз
                            </button>
                            <Link href={`/tracks/${trackId}`} className="btn-ghost px-5 py-3 text-sm">
                                К треку
                            </Link>
                        </div>
                    </div>
                </div>
            )}
        </div>
    );
}