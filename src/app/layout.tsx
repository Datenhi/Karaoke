import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
    title: "Караоке Студия",
    description:
        "Загрузите трек — мы отделим минус от вокала, синхронизируем текст и оценим ваше пение по микрофону",
};

export const viewport: Viewport = {
    themeColor: "#171310",
    width: "device-width",
    initialScale: 1,
};

export default function RootLayout({ children }: LayoutProps<"/">) {
    return (
        <html lang="ru" className="h-full antialiased">
        <body className="min-h-full flex flex-col">{children}</body>
        </html>
    );
}