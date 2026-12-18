import Link from "next/link";
import { prisma } from "@/lib/prisma";
import UploadCard from "@/components/UploadCard";
import { MicIcon, MusicIcon, TimerIcon, UsersIcon } from "@/components/icons";
import { fmtDuration, fmtScore } from "@/lib/format";

export const dynamic = "force-dynamic";

export default async function HomePage() {
    const tracks = await prisma.track.findMany({
        orderBy: { createdAt: "desc" },
        include: { scores: { select: { score: true } } },
    });

    return (
        <main className="flex-1 w-full max-w-5xl mx-auto px-4 sm:px-6 pb-16">
            {/* Заголовок */}
            <header className="pt-12 pb-10 text-center rise">
                <div className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-widest text-[var(--muted)] mb-4">
                    <span className="w-1.5 h-1.5 rounded-full bg-accent pulse-dot" />
                    Кто прочитал - тот сдохнет
                </div>
                <h1 className="text-3xl sm:text-4xl font-bold tracking-tight leading-tight">
                    Караоке Студия
                </h1>
            </header>

            {/* Как это работает */}
            <section className="grid grid-cols-1 sm:grid-cols-3 gap-3 mb-8">
                {[
                    { icon: MusicIcon, title: "1. Загрузка", text: "Трек любого формата: mp3, wav, ogg, flac, m4a" },
                    { icon: MicIcon, title: "2. Разделение", text: "Нейросеть отделяет минус от вокальной партии" },
                    { icon: TimerIcon, title: "3. Пение", text: "Отсчёт 3-2-1, караоке-текст и оценка в реальном времени" },
                ].map(({ icon: Icon, title, text }) => (
                    <div key={title} className="card p-4 flex gap-3 items-start">
                        <div className="mt-0.5 text-accent shrink-0">
                            <Icon width={22} height={22} />
                        </div>
                        <div>
                            <h3 className="font-bold text-sm">{title}</h3>
                            <p className="text-sm text-[var(--muted)] mt-1">{text}</p>
                        </div>
                    </div>
                ))}
            </section>

            <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
                <div className="lg:col-span-3">
                    <UploadCard />
                </div>

                {/* Библиотека */}
                <div className="lg:col-span-2">
                    <div className="card p-5 h-full">
                        <div className="flex items-center gap-2 mb-4">
                            <MusicIcon width={18} height={18} className="text-accent" />
                            <h2 className="font-bold">Библиотека</h2>
                            <span className="text-xs text-[var(--muted)] ml-auto tabular-nums">{tracks.length} трек(ов)</span>
                        </div>
                        {tracks.length === 0 ? (
                            <p className="text-sm text-[var(--muted)] py-8 text-center">
                                Пока пусто. Загрузите первый трек — и устройте концерт!
                            </p>
                        ) : (
                            <ul className="space-y-2 max-h-[420px] overflow-y-auto pr-1">
                                {tracks.map((t) => {
                                    const best = t.scores.length ? Math.max(...t.scores.map((s) => s.score)) : null;
                                    return (
                                        <li key={t.id}>
                                            <Link
                                                href={`/tracks/${t.id}`}
                                                className="block rounded-xl border border-transparent bg-white/[0.03] hover:bg-white/[0.06] hover:border-white/10 transition-colors px-4 py-3"
                                            >
                                                <div className="flex items-center gap-3">
                                                    <div className="flex-1 min-w-0">
                                                        <p className="font-semibold truncate">{t.title}</p>
                                                        <p className="text-xs text-[var(--muted)] truncate">
                                                            {t.artist || "неизвестный исполнитель"}
                                                        </p>
                                                    </div>
                                                    <div className="text-right shrink-0">
                                                        {t.status === "ready" ? (
                                                            <>
                                                                <p className="text-xs text-[var(--muted)]">{fmtDuration(t.durationSec)}</p>
                                                                {best !== null && (
                                                                    <p className="text-sm font-bold text-accent tabular-nums">{fmtScore(best)}</p>
                                                                )}
                                                            </>
                                                        ) : t.status === "processing" ? (
                                                            <span className="text-xs text-accent">обрабатывается…</span>
                                                        ) : (
                                                            <span className="text-xs text-bad">ошибка</span>
                                                        )}
                                                    </div>
                                                </div>
                                            </Link>
                                        </li>
                                    );
                                })}
                            </ul>
                        )}
                        {tracks.length > 0 && (
                            <p className="mt-3 text-xs text-[var(--muted)] flex items-center gap-1.5">
                                <UsersIcon width={14} height={14} />
                                Всего выступлений: {tracks.reduce((acc, t) => acc + t.scores.length, 0)}
                            </p>
                        )}
                    </div>
                </div>
            </div>
        </main>
    );
}