import { notFound, redirect } from "next/navigation";
import Link from "next/link";
import { prisma } from "@/lib/prisma";
import type { LyricsData } from "@/lib/types";
import GameClient from "@/components/sing/GameClient";
import { BackIcon } from "@/components/icons";

export const dynamic = "force-dynamic";

export default async function SingPage({ params }: { params: Promise<{ id: string }> }) {
    const { id } = await params;
    const track = await prisma.track.findUnique({ where: { id } });
    if (!track) notFound();
    if (track.status !== "ready" || !track.hasLyrics) redirect(`/tracks/${id}`);

    const lyrics = track.lyrics as unknown as LyricsData;

    return (
        <main className="flex-1 w-full max-w-5xl mx-auto px-4 sm:px-6 pb-10">
            <div className="pt-5">
                <Link
                    href={`/tracks/${id}`}
                    className="inline-flex items-center gap-2 text-sm text-[var(--muted)] hover:text-white transition-colors"
                >
                    <BackIcon width={16} height={16} />
                    {track.title}
                </Link>
            </div>
            <GameClient
                trackId={id}
                title={track.title}
                artist={track.artist}
                lines={lyrics.lines}
                durationSec={track.durationSec ?? 0}
                alignWords={lyrics.source !== "word-lrc"}
            />
        </main>
    );
}