"use client";

import { useCallback, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { decodeToWav } from "@/lib/wav";
import type { TrackDetail } from "@/lib/types";
import { UploadIcon, SparkIcon } from "./icons";
import { fmtDuration } from "@/lib/format";

type Phase =
    | { kind: "idle" }
    | { kind: "decoding" }
    | { kind: "uploading"; percent: number; total: string }
    | { kind: "processing"; id: string; title: string }
    | { kind: "error"; message: string };

/** Разбирает имя файла на исполнителя и название ("Artist - Title.mp3") */
function guessFromFilename(name: string): { title: string; artist: string } {
    const stem = name.replace(/\.[a-z0-9]+$/i, "").replace(/[_]+/g, " ").trim();
    const m = stem.match(/^(.+?)\s+[-–—]\s+(.+)$/);
    if (m && m[1].length <= 60) {
        return { artist: m[1].trim(), title: m[2].trim() };
    }
    return { title: stem, artist: "" };
}

export default function UploadCard() {
    const router = useRouter();
    const [phase, setPhase] = useState<Phase>({ kind: "idle" });
    const [title, setTitle] = useState("");
    const [artist, setArtist] = useState("");
    const [fileName, setFileName] = useState("");
    const [duration, setDuration] = useState<number | null>(null);
    const [dragOver, setDragOver] = useState(false);
    const inputRef = useRef<HTMLInputElement>(null);

    const pickFile = useCallback((file: File) => {
        if (!file.type.startsWith("audio") && !/\.(mp3|wav|ogg|flac|m4a|aac|opus|wma|aiff?)$/i.test(file.name)) {
            setPhase({ kind: "error", message: "Это не аудиофайл. Поддерживаются mp3, wav, ogg, flac, m4a и другие." });
            return;
        }
        const guess = guessFromFilename(file.name);
        setFileName(file.name);
        setTitle((t) => t || guess.title || "Без названия");
        setArtist((a) => a || guess.artist);
        setPhase({ kind: "idle" });
        setDuration(null);
        // сразу меряем длительность
        const url = URL.createObjectURL(file);
        const audio = new Audio();
        audio.preload = "metadata";
        audio.src = url;
        audio.onloadedmetadata = () => {
            setDuration(audio.duration);
            URL.revokeObjectURL(url);
        };
    }, []);

    const start = useCallback(async () => {
        if (!fileName || phase.kind === "decoding" || phase.kind === "uploading" || phase.kind === "processing") return;
        try {
            const file = inputRef.current?.files?.[0];
            if (!file) {
                setPhase({ kind: "error", message: "Сначала выберите файл трека" });
                return;
            }
            setPhase({ kind: "decoding" });
            const wav = await decodeToWav(file);
            setDuration(wav.duration);

            setPhase({ kind: "uploading", percent: 0, total: (wav.blob.size / 1048576).toFixed(1) });
            const qs = new URLSearchParams({ title: title || "Без названия", artist: artist || "" });

            const resp = await new Promise<{ status: number; body: string }>((resolve, reject) => {
                const xhr = new XMLHttpRequest();
                xhr.open("POST", `/api/tracks?${qs.toString()}`);
                xhr.setRequestHeader("Content-Type", "audio/wav");
                xhr.upload.onprogress = (e) => {
                    if (e.lengthComputable) {
                        setPhase({ kind: "uploading", percent: e.loaded / e.total, total: (wav.blob.size / 1048576).toFixed(1) });
                    }
                };
                xhr.onload = () => resolve({ status: xhr.status, body: xhr.responseText });
                xhr.onerror = () => reject(new Error("Сеть недоступна"));
                xhr.send(wav.blob);
            });

            if (resp.status !== 201) {
                let msg = "Не удалось загрузить трек";
                try {
                    msg = JSON.parse(resp.body).error ?? msg;
                } catch {}
                throw new Error(msg);
            }
            const { id } = JSON.parse(resp.body) as { id: string };
            setPhase({ kind: "processing", id, title: title || "Без названия" });

            // ждём завершения пайплайна (обычно 1–4 минуты)
            let tries = 0;
            let serverErrors = 0; // подряд идущие сбои опроса (сервер моргнул)
            let serverDown = false; // сервер надолго перестал отвечать
            for (;;) {
                await new Promise((r) => setTimeout(r, 2000));
                tries++;
                const r = await fetch(`/api/tracks/${id}`, { cache: "no-store" }).catch(() => null);
                if (r && r.status === 404) {
                    // трека нет в базе: переход на страницу даст 404 — остаёмся и объясняем
                    throw new Error(
                        "Трек не сохранился в библиотеке (база данных приложения сброшена или занята другой копией приложения). " +
                        "Вернитесь на главную страницу и загрузите файл заново.",
                    );
                }
                if (!r || !r.ok) {
                    // временный сбой сервера (сеть/500) — не ведём пользователя в 404,
                    // а терпеливо продолжаем опрос
                    if (++serverErrors >= 15) {
                        // ~30 секунд сплошных ошибок: сервер надолго ушёл
                        serverDown = true;
                        break;
                    }
                    continue;
                }
                serverErrors = 0;
                const t = (await r.json()) as TrackDetail;
                if (t.status === "ready") {
                    router.push(`/tracks/${id}`);
                    return;
                }
                if (t.status === "failed") {
                    throw new Error(t.error ?? "Ошибка обработки");
                }
                if (tries > 400) break; // ~13 минут
            }
            if (serverDown) {
                // трек загружен, но сервер перестал отвечать; на страницу трека идти
                // бессмысленно — она тоже не откроется. Честно говорим, что делать.
                throw new Error(
                    "Сервер приложения перестал отвечать. Трек загружен и появится в библиотеке, " +
                    "когда сервер оживёт (обычно после перезапуска приложения).",
                );
            }
            // обработка затянулась, но трек существует и опрос проходил нормально —
            // ведём на страницу трека: там свой поллинг статуса
            router.push(`/tracks/${id}`);
        } catch (e) {
            setPhase({ kind: "error", message: e instanceof Error ? e.message : "Неизвестная ошибка" });
        }
    }, [fileName, title, artist, phase.kind, router]);

    const busy = phase.kind === "decoding" || phase.kind === "uploading" || phase.kind === "processing";

    return (
        <div className="card p-6 md:p-7">
            <div className="flex items-center gap-3 mb-4">
                <div className="w-10 h-10 rounded-xl bg-accent flex items-center justify-center text-accent-ink shrink-0">
                    <UploadIcon width={22} height={22} />
                </div>
                <div>
                    <h2 className="text-lg font-bold">Загрузка трека</h2>
                    <p className="text-sm text-[var(--muted)]">mp3, wav, ogg, flac, m4a — конвертация произойдёт автоматически</p>
                </div>
            </div>

            <div
                className={`rounded-xl border-2 border-dashed transition-colors cursor-pointer px-4 py-8 text-center ${
                    dragOver ? "border-accent bg-accent-soft" : "border-white/15 hover:border-white/30"
                }`}
                onDragOver={(e) => {
                    e.preventDefault();
                    setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={(e) => {
                    e.preventDefault();
                    setDragOver(false);
                    const f = e.dataTransfer.files?.[0];
                    if (f) pickFile(f);
                }}
                onClick={() => inputRef.current?.click()}
            >
                <input
                    ref={inputRef}
                    type="file"
                    accept="audio/*,.mp3,.wav,.ogg,.flac,.m4a,.aac,.opus"
                    className="hidden"
                    onChange={(e) => {
                        const f = e.target.files?.[0];
                        if (f) pickFile(f);
                    }}
                />
                {fileName ? (
                    <div>
                        <p className="font-semibold truncate max-w-full">{fileName}</p>
                        <p className="text-sm text-[var(--muted)] mt-1">
                            {duration ? fmtDuration(duration) : "…"} · нажмите, чтобы заменить
                        </p>
                    </div>
                ) : (
                    <div>
                        <p className="font-semibold">Перетащите файл сюда</p>
                        <p className="text-sm text-[var(--muted)] mt-1">или нажмите для выбора</p>
                    </div>
                )}
            </div>

            {(fileName || phase.kind === "error") && phase.kind !== "processing" && (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mt-4">
                    <div>
                        <label className="text-xs font-semibold text-[var(--muted)] uppercase tracking-wide">Название</label>
                        <input className="input w-full mt-1" value={title} onChange={(e) => setTitle(e.target.value)} placeholder="Песня" />
                    </div>
                    <div>
                        <label className="text-xs font-semibold text-[var(--muted)] uppercase tracking-wide">Исполнитель</label>
                        <input className="input w-full mt-1" value={artist} onChange={(e) => setArtist(e.target.value)} placeholder="Артист" />
                    </div>
                </div>
            )}

            {phase.kind === "uploading" && (
                <div className="mt-4">
                    <div className="flex justify-between text-sm mb-1.5">
                        <span>Загрузка на сервер…</span>
                        <span className="tabular-nums">{Math.round(phase.percent * 100)}% · {phase.total} МБ</span>
                    </div>
                    <div className="h-2 rounded-full bg-white/10 overflow-hidden">
                        <div className="h-full shimmer-bar rounded-full" style={{ width: `${phase.percent * 100}%` }} />
                    </div>
                </div>
            )}

            {phase.kind === "processing" && (
                <div className="mt-4 rounded-xl bg-inset border border-white/10 p-4">
                    <div className="flex items-center gap-2 text-sm font-semibold">
                        <SparkIcon width={16} height={16} className="text-accent" />
                        Идёт обработка: разделение минуса и вокала нейросетью…
                    </div>
                    <div className="h-2 mt-3 rounded-full bg-white/10 overflow-hidden">
                        <div className="h-full w-full shimmer-bar" />
                    </div>
                    <p className="text-xs text-[var(--muted)] mt-2">
                        Обычно занимает 1–4 минуты. Не закрывайте страницу — мы автоматически откроем трек, когда он будет готов.
                    </p>
                </div>
            )}

            {phase.kind === "error" && (
                <p className="mt-4 text-sm text-bad bg-bad/10 border border-bad/30 rounded-xl px-4 py-3">{phase.message}</p>
            )}

            {phase.kind !== "processing" && (
                <button
                    className="btn-primary w-full mt-4 py-3 text-base"
                    disabled={!fileName || busy}
                    onClick={start}
                >
                    {phase.kind === "decoding"
                        ? "Декодирование…"
                        : phase.kind === "uploading"
                            ? "Загрузка…"
                            : "Загрузить и обработать"}
                </button>
            )}
        </div>
    );
}