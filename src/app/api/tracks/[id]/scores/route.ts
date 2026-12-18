import { NextResponse } from "next/server";
import { prisma } from "@/lib/prisma";

export const dynamic = "force-dynamic";

interface Ctx {
    params: Promise<{ id: string }>;
}

/** GET /api/tracks/:id/scores — таблица результатов трека */
export async function GET(_req: Request, ctx: Ctx) {
    const { id } = await ctx.params;
    const scores = await prisma.score.findMany({
        where: { trackId: id },
        orderBy: { score: "desc" },
        take: 50,
    });
    return NextResponse.json(
        scores.map((s) => ({
            id: s.id,
            player: s.player,
            score: s.score,
            accuracy: s.accuracy,
            maxCombo: s.maxCombo,
            createdAt: s.createdAt.toISOString(),
        })),
    );
}

function clampInt(v: unknown, min: number, max: number): number | null {
    const n = typeof v === "number" ? v : Number(v);
    if (!Number.isFinite(n)) return null;
    return Math.max(min, Math.min(max, Math.round(n)));
}

/** POST /api/tracks/:id/scores — сохранить результат выступления */
export async function POST(req: Request, ctx: Ctx) {
    const { id } = await ctx.params;
    const body = (await req.json().catch(() => null)) as
        | { player?: unknown; score?: unknown; accuracy?: unknown; maxCombo?: unknown }
        | null;
    if (!body) return NextResponse.json({ error: "Некорректный JSON" }, { status: 400 });

    const track = await prisma.track.findUnique({ where: { id } });
    if (!track) return NextResponse.json({ error: "Трек не найден" }, { status: 404 });

    const player = typeof body.player === "string" && body.player.trim() ? body.player.trim().slice(0, 40) : "Гость";
    const score = clampInt(body.score, 0, 10000);
    const accuracy = clampInt(body.accuracy, 0, 100);
    const maxCombo = clampInt(body.maxCombo, 0, 10000) ?? 0;
    if (score === null || accuracy === null) {
        return NextResponse.json({ error: "Некорректные значения счёта" }, { status: 400 });
    }

    const created = await prisma.score.create({
        data: { trackId: id, player, score, accuracy, maxCombo },
    });
    return NextResponse.json(
        {
            id: created.id,
            player: created.player,
            score: created.score,
            accuracy: created.accuracy,
            maxCombo: created.maxCombo,
            createdAt: created.createdAt.toISOString(),
        },
        { status: 201 },
    );
}