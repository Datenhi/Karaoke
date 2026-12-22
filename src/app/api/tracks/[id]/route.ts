import { NextResponse } from "next/server";
import fs from "node:fs/promises";
import path from "node:path";
import { prisma } from "@/lib/prisma";
import { readStatus, readResult, removeTrackDir, trackDir, FILES, fileExists } from "@/lib/storage";
import { startWordAlignment } from "@/lib/alignSpawn";
import type { KaraokeLine, KaraokeWord, LyricsData, TrackDetail, TrackStatus } from "@/lib/types";
import { distributeWords } from "@/lib/timing";

export const dynamic = "force-dynamic";

// Next.js 16: params — Promise
interface Ctx {
    params: Promise<{ id: string }>;
}

async function loadDetail(id: string) {
    let track = await prisma.track.findUnique({
        where: { id },
        include: { scores: { orderBy: { score: "desc" }, take: 10 } },
    });
    if (!track) return null;

    // Если обработка завершена (есть result.json) — фиксируем это в БД
    if (track.status === "processing") {
        const result = await readResult(id);
        if (result) {
            if (result.ok) {
                track = await prisma.track.update({
                    where: { id },
                    data: {
                        status: "ready",
                        mode: result.mode ?? null,
                        durationSec: result.durationSec ?? null,
                        warning: result.warning ?? null,
                    },
                    include: { scores: { orderBy: { score: "desc" }, take: 10 } },
                });
            } else {
                track = await prisma.track.update({
                    where: { id },
                    data: { status: "failed", error: result.error ?? "Ошибка обработки" },
                    include: { scores: { orderBy: { score: "desc" }, take: 10 } },
                });
            }
        }
    }

    const pipeline = track.status === "processing" ? await readStatus(id) : null;

    const best = track.scores.length ? Math.max(...track.scores.map((s) => s.score)) : null;
    const playsCount = await prisma.score.count({ where: { trackId: id } });

    const dto: TrackDetail = {
        id: track.id,
        title: track.title,
        artist: track.artist,
        status: track.status as TrackStatus,
        error: track.error,
        mode: (track.mode as "ai" | "dsp" | null) ?? null,
        warning: track.warning,
        durationSec: track.durationSec,
        hasLyrics: track.hasLyrics,
        createdAt: track.createdAt.toISOString(),
        bestScore: best,
        playsCount,
        lyrics: (track.lyrics as LyricsData | null) ?? null,
        scores: track.scores.map((s) => ({
            id: s.id,
            player: s.player,
            score: s.score,
            accuracy: s.accuracy,
            maxCombo: s.maxCombo,
            createdAt: s.createdAt.toISOString(),
        })),
        pipeline,
    };
    return dto;
}

/** GET /api/tracks/:id — карточка трека (+ прогресс обработки) */
export async function GET(_req: Request, ctx: Ctx) {
    const { id } = await ctx.params;
    const dto = await loadDetail(id);
    if (!dto) return NextResponse.json({ error: "Трек не найден" }, { status: 404 });
    return NextResponse.json(dto);
}

function sanitizeLyrics(input: unknown): LyricsData | null {
    if (!input || typeof input !== "object") return null;
    const obj = input as { source?: unknown; lines?: unknown };
    const source = obj.source === "lrc" || obj.source === "editor" || obj.source === "word-lrc" || obj.source === "online" ? obj.source : "editor";
    if (!Array.isArray(obj.lines) || obj.lines.length === 0 || obj.lines.length > 500) return null;

    const lines: KaraokeLine[] = [];
    for (const rawLine of obj.lines) {
        if (!rawLine || typeof rawLine !== "object") return null;
        const l = rawLine as { text?: unknown; start?: unknown; end?: unknown; words?: unknown };
        if (typeof l.text !== "string" || typeof l.start !== "number" || !Number.isFinite(l.start) || l.start < 0 || l.start > 7200) return null;
        if (typeof l.end !== "number" || !Number.isFinite(l.end)) return null;
        const words: KaraokeWord[] = [];
        if (Array.isArray(l.words)) {
            for (const rawWord of l.words) {
                const w = rawWord as { text?: unknown; start?: unknown; end?: unknown };
                if (
                    typeof w.text === "string" &&
                    typeof w.start === "number" && Number.isFinite(w.start) &&
                    typeof w.end === "number" && Number.isFinite(w.end) &&
                    w.end > w.start
                ) {
                    words.push({ text: w.text.slice(0, 80), start: w.start, end: w.end });
                }
            }
        }
        lines.push({ text: l.text.slice(0, 300), start: l.start, end: l.end, words });
    }
    lines.sort((a, b) => a.start - b.start);
    // страховка: если слова без таймингов — распределяем по слогам на сервере
    for (let i = 0; i < lines.length; i++) {
        const cur = lines[i];
        const next = lines[i + 1];
        if (next && cur.end <= cur.start) {
            cur.end = Math.max(cur.start + 0.4, next.start - 0.08);
        } else if (!next && cur.end <= cur.start) {
            cur.end = cur.start + 4.5;
        }
        if (cur.words.length === 0) {
            cur.words = distributeWords(cur.text, cur.start, cur.end);
        }
    }
    return { source, lines };
}

/** PATCH /api/tracks/:id — имя, исполнитель, текст песни */
export async function PATCH(req: Request, ctx: Ctx) {
    const { id } = await ctx.params;
    const body = (await req.json().catch(() => null)) as
        | { title?: string; artist?: string; lyrics?: unknown }
        | null;
    if (!body) return NextResponse.json({ error: "Некорректный JSON" }, { status: 400 });

    const track = await prisma.track.findUnique({ where: { id } });
    if (!track) return NextResponse.json({ error: "Трек не найден" }, { status: 404 });

    const data: Record<string, unknown> = {};
    if (typeof body.title === "string" && body.title.trim()) data.title = body.title.trim().slice(0, 120);
    if (typeof body.artist === "string") data.artist = body.artist.trim().slice(0, 120);
    if (body.lyrics !== undefined) {
        const lyrics = sanitizeLyrics(body.lyrics);
        if (!lyrics) return NextResponse.json({ error: "Некорректный текст песни" }, { status: 400 });
        data.lyrics = lyrics;
        data.hasLyrics = lyrics.lines.length > 0;
    }

    await prisma.track.update({ where: { id }, data });

    // Текст обновился — пословное выравнивание по вокалу нужно пересчитать
    // (не ждём результата: клиент опрашивает /align сам)
    if (data.lyrics) {
        const updated = await prisma.track.findUnique({ where: { id } });
        const lyrics = updated?.lyrics as { source?: string } | null;
        if (
            updated &&
            updated.status === "ready" &&
            lyrics &&
            lyrics.source !== "word-lrc" &&
            (await fileExists(path.join(trackDir(id), FILES.vocalsWav)))
        ) {
            void startWordAlignment(id).catch(() => {});
        } else if (lyrics?.source === "word-lrc") {
            // пословные метки в самом тексте — серверное выравнивание не нужно
            void fs.rm(path.join(trackDir(id), FILES.alignment), { force: true }).catch(() => {});
            void fs.rm(path.join(trackDir(id), FILES.alignStatus), { force: true }).catch(() => {});
        }
    }

    const dto = await loadDetail(id);
    return NextResponse.json(dto);
}

/** DELETE /api/tracks/:id */
export async function DELETE(_req: Request, ctx: Ctx) {
    const { id } = await ctx.params;
    const track = await prisma.track.findUnique({ where: { id } });
    if (!track) return NextResponse.json({ error: "Трек не найден" }, { status: 404 });
    await prisma.track.delete({ where: { id } });
    await removeTrackDir(id);
    return NextResponse.json({ ok: true });
}