import { notFound, redirect } from "next/navigation";
import Link from "next/link";
import { prisma } from "@/lib/prisma";
import type { LyricsData } from "@/lib/types";
import SyncEditor from "@/components/SyncEditor";
import { BackIcon } from "@/components/icons";

export const dynamic = "force-dynamic";

export default async function SyncPage({ params }: { params: Promise<{ id: string }> }) {
    const { id } = await params;
    const track = await prisma.track.findUnique({ where: { id } });
    if (!track) notFound();
    if (track.status !== "ready") redirect(`/tracks/${id}`);

    return (
        <main className="flex-1 w-full max-w-5xl mx-auto px-4 sm:px-6 pb-16">
            <div className="pt-6 pb-4 flex items-center justify-between gap-4">
                <Link
                    href={`/tracks/${id}`}
                    className="inline-flex items-center gap-2 text-sm text-[var(--muted)] hover:text-white transition-colors"
                >
                    <BackIcon width={16} height={16} />
                    {track.title}
                </Link>
            </div>
            <SyncEditor
                trackId={id}
                title={track.title}
                initialLyrics={(track.lyrics as LyricsData | null) ?? null}
                initialText={""}
            />
        </main>
    );
}