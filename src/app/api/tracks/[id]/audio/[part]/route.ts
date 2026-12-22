import { NextResponse } from "next/server";
import { createReadStream, statSync } from "node:fs";
import path from "node:path";
import { Readable } from "node:stream";
import { trackDir, FILES, fileExists } from "@/lib/storage";

export const dynamic = "force-dynamic";

interface Ctx {
    params: Promise<{ id: string; part: string }>;
}

const PARTS: Record<string, string[]> = {
    // предпочитаем mp3, но на случай отсутствия — wav
    instrumental: [FILES.instrumental, FILES.instrumentalWav],
    vocals: [FILES.vocals, FILES.vocalsWav],
    source: [FILES.source],
};

function contentType(file: string): string {
    if (file.endsWith(".mp3")) return "audio/mpeg";
    if (file.endsWith(".wav")) return "audio/wav";
    return "application/octet-stream";
}

/** GET /api/tracks/:id/audio/:part — стриминг аудио с поддержкой Range */
export async function GET(req: Request, ctx: Ctx) {
    const { id, part } = await ctx.params;
    const candidates = PARTS[part];
    if (!candidates || !/^[a-zA-Z0-9_-]+$/.test(id)) {
        return NextResponse.json({ error: "Некорректный запрос" }, { status: 400 });
    }

    let file: string | null = null;
    for (const name of candidates) {
        const p = path.join(trackDir(id), name);
        if (await fileExists(p)) {
            file = p;
            break;
        }
    }
    if (!file) {
        return NextResponse.json({ error: "Аудио ещё не готово или трек не найден" }, { status: 404 });
    }

    // turbopackIgnore: путь зависит от БД (KARAOKE_STORAGE_ROOT) — без этого
    // трассировщик утащит весь корень проекта в standalone-сборку
    const stat = statSync(/*turbopackIgnore: true*/ file);
    const size = stat.size;

    const range = req.headers.get("range");
    if (range) {
        const m = range.match(/bytes=(\d*)-(\d*)/);
        if (m) {
            const start = m[1] ? parseInt(m[1], 10) : 0;
            let end = m[2] ? parseInt(m[2], 10) : size - 1;
            if (Number.isNaN(start) || Number.isNaN(end) || start > end || start >= size) {
                return new NextResponse(null, {
                    status: 416,
                    headers: { "Content-Range": `bytes */${size}` },
                });
            }
            end = Math.min(end, size - 1);
            const stream = createReadStream(/*turbopackIgnore: true*/ file, { start, end });
            return new NextResponse(Readable.toWeb(stream) as unknown as ReadableStream, {
                status: 206,
                headers: {
                    "Content-Type": contentType(file),
                    "Content-Length": String(end - start + 1),
                    "Content-Range": `bytes ${start}-${end}/${size}`,
                    "Accept-Ranges": "bytes",
                    "Cache-Control": "no-cache",
                },
            });
        }
    }

    const stream = createReadStream(/*turbopackIgnore: true*/ file);
    return new NextResponse(Readable.toWeb(stream) as unknown as ReadableStream, {
        status: 200,
        headers: {
            "Content-Type": contentType(file),
            "Content-Length": String(size),
            "Accept-Ranges": "bytes",
            "Cache-Control": "no-cache",
        },
    });
}