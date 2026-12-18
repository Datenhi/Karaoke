import { NextResponse } from "next/server";
import fs from "node:fs/promises";
import path from "node:path";
import { trackDir, FILES, fileExists } from "@/lib/storage";

export const dynamic = "force-dynamic";

interface Ctx {
    params: Promise<{ id: string }>;
}

/** GET /api/tracks/:id/pitch — опорная мелодия вокала (PitchContour) */
export async function GET(_req: Request, ctx: Ctx) {
    const { id } = await ctx.params;
    if (!/^[a-zA-Z0-9_-]+$/.test(id)) {
        return NextResponse.json({ error: "Некорректный запрос" }, { status: 400 });
    }
    const file = path.join(trackDir(id), FILES.pitch);
    if (!(await fileExists(file))) {
        return NextResponse.json({ error: "Мелодия ещё не готова" }, { status: 404 });
    }
    try {
        const data = JSON.parse(await fs.readFile(file, "utf-8"));
        return NextResponse.json(data);
    } catch {
        return NextResponse.json({ error: "Не удалось прочитать мелодию" }, { status: 500 });
    }
}
