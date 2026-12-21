import { NextResponse } from "next/server";

export const dynamic = "force-dynamic";

/**
 * Поиск синхронизированного текста песен в открытой базе LRCLIB (lrclib.net).
 * База бесплатная, CORS открыт, просит информативный User-Agent.
 */

interface LrcLibHit {
    id: number;
    trackName: string;
    artistName: string;
    albumName: string | null;
    duration: number | null;
    instrumental: boolean;
    plainLyrics: string | null;
    syncedLyrics: string | null;
}

export interface LyricsHitDto {
    id: number;
    trackName: string;
    artistName: string;
    albumName: string | null;
    duration: number | null;
    syncedLyrics: string;
}

const UA = "KaraokeStudio/1.0 (https://github.com/Datenhi/Karaoke)";
const TIMEOUT = 10_000; // 10 секунд на запрос к базе

async function queryLrcLib(qs: string): Promise<LrcLibHit[]> {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), TIMEOUT);
    try {
        const r = await fetch(`https://lrclib.net/api/search?${qs}`, {
            headers: { "User-Agent": UA },
            signal: ctrl.signal,
            cache: "no-store",
        });
        if (!r.ok) return [];
        const data = (await r.json()) as unknown;
        return Array.isArray(data) ? (data as LrcLibHit[]) : [];
    } finally {
        clearTimeout(timer);
    }
}

/**
 * GET /api/lyrics/search?title=&artist=&duration=
 * Возвращает варианты с синхронизированным текстом (готовым LRC),
 * отсортированные по близости длительности к длительности трека.
 */
export async function GET(req: Request) {
    const { searchParams } = new URL(req.url);
    const title = (searchParams.get("title") ?? "").trim().slice(0, 120);
    const artist = (searchParams.get("artist") ?? "").trim().slice(0, 120);
    const duration = Number(searchParams.get("duration")) || null;

    if (!title || title === "Без названия") {
        return NextResponse.json({ error: "Не указано название трека" }, { status: 400 });
    }

    const attempts: string[] = [];
    if (artist) {
        attempts.push(`track_name=${encodeURIComponent(title)}&artist_name=${encodeURIComponent(artist)}`);
    }
    attempts.push(`q=${encodeURIComponent(artist ? `${artist} ${title}` : title)}`);

    let hits: LrcLibHit[] = [];
    let offline = true;
    for (const qs of attempts) {
        let batch: LrcLibHit[];
        try {
            batch = await queryLrcLib(qs);
        } catch {
            continue;
        }
        offline = false;
        const synced = batch.filter((h) => h.syncedLyrics && !h.instrumental);
        if (synced.length > 0) {
            hits = synced;
            break;
        }
    }

    if (offline) {
        return NextResponse.json(
            { results: [], warning: "Нет доступа к lrclib.net — проверьте подключение к интернету" },
            { status: 200 },
        );
    }

    const seen = new Set<string>();
    const unique: LrcLibHit[] = [];
    for (const h of hits) {
        const key = `${h.artistName}|${h.trackName}|${Math.round(h.duration ?? 0)}`;
        if (seen.has(key)) continue;
        seen.add(key);
        unique.push(h);
    }

    if (duration !== null) {
        unique.sort((a, b) => {
            const da = a.duration !== null ? Math.abs(a.duration - duration) : 1e9;
            const db = b.duration !== null ? Math.abs(b.duration - duration) : 1e9;
            return da - db;
        });
    }

    const results: LyricsHitDto[] = unique.slice(0, 10).map((h) => ({
        id: h.id,
        trackName: h.trackName,
        artistName: h.artistName,
        albumName: h.albumName,
        duration: h.duration,
        syncedLyrics: h.syncedLyrics as string,
    }));

    return NextResponse.json({ results });
}