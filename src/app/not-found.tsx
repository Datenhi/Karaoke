import Link from "next/link";
import { HomeIcon } from "@/components/icons";

/**
 * Собственная страница «не найдено» вместо чёрного тупика Next.js.
 * Сюда попадают и несуществующие адреса, и треки, которых нет в библиотеке
 * (например, загрузка была прервана или данные приложения сброшены).
 */
export default function NotFound() {
    return (
        <main className="flex-1 w-full max-w-xl mx-auto px-4 sm:px-6 pb-16 flex items-center justify-center">
            <div className="card p-8 text-center rise w-full">
                <div className="w-16 h-16 mx-auto rounded-2xl bg-accent-soft border border-accent-line/50 flex items-center justify-center text-accent mb-5">
                    <HomeIcon width={30} height={30} />
                </div>
                <p className="text-6xl font-black tabular-nums text-[var(--faint)]">404</p>
                <h1 className="text-xl font-bold mt-3">Страница не найдена</h1>
                <p className="text-sm text-[var(--muted)] mt-3 leading-relaxed">
                    Все пошло по пизде
                </p>
                <Link
                    href="/"
                    className="btn-primary inline-flex items-center gap-2 px-6 py-3 text-sm mt-6"
                >
                    <HomeIcon width={16} height={16} />
                    В библиотеку
                </Link>
            </div>
        </main>
    );
}