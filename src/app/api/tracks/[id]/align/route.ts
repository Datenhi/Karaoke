import { NextResponse } from "next/server";
import path from "node:path";
import { prisma } from "@/lib/prisma";
import { trackDir, FILES, fileExists } from "@/lib/storage";
import { readAlignState, startWordAlignment } from "@/lib/alignSpawn";

export const dynamic = "force-dynamic";

interface Ctx {
    params: Promise<{ id: string }>;
}

/** GET /api/tracks/:id/align — состояние пословного выравнивания текста по вокалу */
export async function GET(_req: Request, ctx: Ctx) {
    const { id } = await ctx.params;
    if (!/^[a-zA-Z0-9_-]+$/.test(id)) {
        return NextResponse.json({ error: "Некорректный запрос" }, { status: 400 });
    }
    const state = await readAlignState(id);
    return NextResponse.json(state);
}

/** POST /api/tracks/:id/align — запустить выравнивание вручную */
export async function POST(_req: Request, ctx: Ctx) {
    const { id } = await ctx.params;
    if (!/^[a-zA-Z0-9_-]+$/.test(id)) {
        return NextResponse.json({ error: "Некорректный запрос" }, { status: 400 });
    }

    const track = await prisma.track.findUnique({ where: { id } });
    if (!track) return NextResponse.json({ error: "Трек не найден" }, { status: 404 });
    if (track.status !== "ready") {
        return NextResponse.json({ error: "Дождитесь окончания обработки трека" }, { status: 400 });
    }
    const lyrics = track.lyrics as { source?: string } | null;
    if (!lyrics) {
        return NextResponse.json({ error: "Сначала добавьте текст песни" }, { status: 400 });
    }
    if (lyrics.source === "word-lrc") {
        return NextResponse.json({ error: "В тексте уже есть пословные метки" }, { status: 400 });
    }
    if (!(await fileExists(path.join(trackDir(id), FILES.vocalsWav)))) {
        return NextResponse.json({ error: "Вокальная дорожка не найдена" }, { status: 400 });
    }

    const result = await startWordAlignment(id);
    if (result === "skipped") {
        return NextResponse.json({ error: "Не удалось запустить выравнивание" }, { status: 400 });
    }
    return NextResponse.json(await readAlignState(id));
}