import { notFound } from "next/navigation";
import Link from "next/link";
import { prisma } from "@/lib/prisma";
import { readStatus, readResult } from "@/lib/storage";
import type { LyricsData, TrackStatus } from "@/lib/types";
import TrackDetailClient from "@/components/TrackDetailClient";
import { BackIcon } from "@/components/icons";

export const dynamic = "force-dynamic";

export default async function TrackPage({ params }: { params: Promise<{ id: string }> }) {
    const { id } = await params;
    let track = await prisma.track.findUnique({
        where: { id },
        include: { scores: { orderBy: { score: "desc" }, take: 10 } },
    });
    if (!track) notFound();

    // если пайплайн уже завершился — зафиксируем статус в БД (иначе это сделает API при опросе)
    if (track.status === "processing") {
        const result = await readResult(id);
        if (result?.ok) {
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
        } else if (result && !result.ok) {
            track = await prisma.track.update({
                where: { id },
                data: { status: "failed", error: result.error ?? "Ошибка обработки" },
                include: { scores: { orderBy: { score: "desc" }, take: 10 } },
            });
        }
    }

    const pipeline = track.status === "processing" ? await readStatus(id) : null;
    const best = track.scores.length ? Math.max(...track.scores.map((s) => s.score)) : null;
    const playsCount = await prisma.score.count({ where: { trackId: id } });

    const detail = {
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
        pipeline: pipeline ?? null,
    };

    return (
        <main className="flex-1 w-full max-w-5xl mx-auto px-4 sm:px-6 pb-16">
            <div className="pt-6 pb-4">
                <Link
                    href="/"
                    className="inline-flex items-center gap-2 text-sm text-[var(--muted)] hover:text-white transition-colors"
                >
                    <BackIcon width={16} height={16} />
                    Все треки
                </Link>
            </div>
            <TrackDetailClient initial={detail} />
        </main>
    );
}