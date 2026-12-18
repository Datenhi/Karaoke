import { NextResponse } from "next/server";
import fs from "node:fs/promises";
import path from "node:path";
import { prisma } from "@/lib/prisma";
import { ensureDirs, TRACKS_ROOT } from "@/lib/storage";
import { startPipeline } from "@/lib/pipelineSpawn";

export const dynamic = "force-dynamic";

const MAX_BYTES = 120 * 1024 * 1024; // 120 МБ

/** GET /api/tracks — список треков */
export async function GET() {
    const tracks = await prisma.track.findMany({
        orderBy: { createdAt: "desc" },
        include: { scores: { select: { score: true } } },
    });
    return NextResponse.json(
        tracks.map((t) => ({
            id: t.id,
            title: t.title,
            artist: t.artist,
            status: t.status,
            error: t.error,
            mode: t.mode,
            warning: t.warning,
            durationSec: t.durationSec,
            hasLyrics: t.hasLyrics,
            createdAt: t.createdAt.toISOString(),
            bestScore: t.scores.length ? Math.max(...t.scores.map((s) => s.score)) : null,
            playsCount: t.scores.length,
        })),
    );
}

/** POST /api/tracks?title=&artist= — тело: PCM WAV (декодирован браузером) */
export async function POST(req: Request) {
    await ensureDirs();

    const url = new URL(req.url);
    const title = (url.searchParams.get("title") ?? "").trim().slice(0, 120);
    const artist = (url.searchParams.get("artist") ?? "").trim().slice(0, 120);

    const body = await req.arrayBuffer();
    if (body.byteLength < 1000) {
        return NextResponse.json({ error: "Пустой файл" }, { status: 400 });
    }
    if (body.byteLength > MAX_BYTES) {
        return NextResponse.json({ error: "Файл больше 120 МБ" }, { status: 413 });
    }
    const head = Buffer.from(body.slice(0, 12));
    if (head.toString("ascii", 0, 4) !== "RIFF" || head.toString("ascii", 8, 12) !== "WAVE") {
        return NextResponse.json({ error: "Ожидался WAV (декодированный браузером)" }, { status: 400 });
    }

    const track = await prisma.track.create({
        data: {
            title: title || "Без названия",
            artist: artist || "",
            status: "processing",
        },
    });

    const dir = path.join(TRACKS_ROOT, track.id);
    await fs.mkdir(dir, { recursive: true });
    await fs.writeFile(path.join(dir, "source.wav"), Buffer.from(body));

    startPipeline(track.id);

    return NextResponse.json({ id: track.id }, { status: 201 });
}