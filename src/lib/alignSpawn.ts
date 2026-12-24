import { spawn } from "node:child_process";
import fs from "node:fs/promises";
import path from "node:path";
import { prisma } from "./prisma";
import { trackDir, FILES, fileExists, readTrackJson, pipelineScriptPath } from "./storage";
import type { AlignState, WordAlignment } from "./types";

/** Интерпретатор Python (как в pipelineSpawn). */
const PYTHON = process.env.KARAOKE_PYTHON || "python3";

/** Статус-файл пословного выравнивания (пишет pipeline.py align) */
interface AlignStatusFile {
    stage: "running" | "done" | "failed";
    progress: number;
    message?: string;
}

const STALE_MS = 20 * 60 * 1000; // «зависший» статус старше 20 минут не считаем живым

async function mtimeMs(p: string): Promise<number | null> {
    try {
        const st = await fs.stat(p);
        return st.mtimeMs;
    } catch {
        return null;
    }
}

/** Текущее состояние пословного выравнивания трека (для клиента) */
export async function readAlignState(id: string): Promise<AlignState> {
    const status = await readTrackJson<AlignStatusFile>(id, FILES.alignStatus);
    if (!status) return { state: "none" };
    if (status.stage === "running") {
        // старый «running» без обновлений — считаем мёртвым
        const mt = await mtimeMs(path.join(trackDir(id), FILES.alignStatus));
        if (mt !== null && Date.now() - mt > STALE_MS) return { state: "failed", message: "Выравнивание прервано" };
        return { state: "running", progress: status.progress, message: status.message };
    }
    if (status.stage === "failed") return { state: "failed", message: status.message };
    const alignment = await readTrackJson<WordAlignment>(id, FILES.alignment);
    return { state: "ready", alignment, message: status.message };
}

/** Если выравниватель умер молча — фиксируем провал, иначе клиент будет
 *  ждать вечно. Готовый статус (done/failed с осмысленным сообщением
 *  pipeline) НЕ перезаписываем: поздний exit≠0 (например, PyInstaller
 *  чистит ресурсы после записанного результата) не должен затирать
 *  корректный результат «Выравнивание завершилось с ошибкой»-стиля. */
function ensureAlignStatusOnFailure(trackId: string, error: string) {
    const statusPath = path.join(trackDir(trackId), FILES.alignStatus);
    setTimeout(() => {
        Promise.all([
            fileExists(statusPath),
            fs.readFile(statusPath, "utf-8").catch(() => null),
        ])
            .then(([exists, content]) => {
                if (exists) {
                    try {
                        const st = JSON.parse(content as string) as { stage?: string };
                        // статус уже финальный — не трогаем
                        if (st.stage === "done" || st.stage === "failed") return;
                    } catch {
                        // битый файл — перезапишем
                    }
                }
                return fs.writeFile(
                    statusPath,
                    JSON.stringify({ stage: "failed", progress: 0, message: error }),
                    "utf-8",
                );
            })
            .catch(() => {});
    }, 1500);
}

/**
 * Запускает пословное выравнивание текста по вокалу (pipeline.py align).
 * В dev-режиме — python3 python/pipeline.py align <trackId>;
 * в десктоп-сборке — pipeline.exe align <trackId> (KARAOKE_PIPELINE_CMD)
 * либо отдельная команда KARAOKE_ALIGN_CMD.
 */
export async function startWordAlignment(trackId: string): Promise<"started" | "running" | "skipped"> {
    // уже идёт — не плодим процессы
    const current = await readAlignState(trackId);
    if (current.state === "running") return "running";

    const track = await prisma.track.findUnique({ where: { id: trackId } });
    if (!track?.lyrics) return "skipped";
    const lyrics = track.lyrics as { source?: string; lines?: { text: string; start: number; end: number }[] };
    if (!lyrics.lines?.length) return "skipped";
    if (lyrics.source === "word-lrc") return "skipped"; // пословные метки уже есть
    if (!(await fileExists(path.join(trackDir(trackId), FILES.vocalsWav)))) return "skipped";

    // вход выравнивания: текст + построчные метки LRC
    await fs.writeFile(
        path.join(trackDir(trackId), FILES.lyricsInput),
        JSON.stringify({
            source: lyrics.source ?? "editor",
            lines: lyrics.lines.map((l) => ({ text: l.text, start: l.start, end: l.end })),
        }),
        "utf-8",
    );
    // прежний итог больше не актуален
    await fs.rm(path.join(trackDir(trackId), FILES.alignment), { force: true });
    await fs.rm(path.join(trackDir(trackId), FILES.alignStatus), { force: true });

    const alignCmd = process.env.KARAOKE_ALIGN_CMD;
    const pipelineCmd = process.env.KARAOKE_PIPELINE_CMD;
    let child;
    if (alignCmd && !alignCmd.includes(" ")) {
        child = spawn(alignCmd, [trackId], { cwd: trackDir(trackId), detached: true, stdio: "ignore" });
    } else if (pipelineCmd) {
        // spawn(command, args) принимает путь с пробелами как ЕДИНЫЙ аргумент
        // командного файла — цитирование делает сам модуль child_process.
        // Прежняя проверка «пути без пробелов» выкидывала эту ветку в
        // Windows-установке (C:\Program Files\...) и align улетал в fallback
        // на «python3» — которого в Windows нет: Microsoft Store stub
        // завершается с кодом 2 («Выравнивание завершилось с ошибкой (код 2)»).
        // Полный пайплайн (pipelineSpawn.ts) этой проверки не имеет и работал.
        child = spawn(pipelineCmd, ["align", trackId], {
            cwd: trackDir(trackId),
            detached: true,
            stdio: "ignore",
        });
    } else {
        // dev-режим без собранного pipeline.exe: в Windows «python3» обычно
        // отсутствует (или это Store-stub с кодом 2) — пробуем python, потом py.
        const py =
            process.platform === "win32" &&
            (!PYTHON || PYTHON === "python3")
                ? "python"
                : PYTHON;
        child = spawn(/*turbopackIgnore: true*/ py, [pipelineScriptPath(), "align", trackId], {
            cwd: trackDir(trackId),
            detached: true,
            stdio: "ignore",
            env: { ...process.env, PYTHONUNBUFFERED: "1" },
        });
    }
    child.on("error", (e) => {
        console.error("align spawn failed:", e);
        ensureAlignStatusOnFailure(trackId, `Не удалось запустить выравнивание: ${e.message}`);
    });
    child.on("exit", (code) => {
        if (code === 0) return;
        console.error(`align exited with code ${code}`);
        // код ошибки в сообщении: сразу видно, ЧТО именно упало.
        // 1 — сбой внутри pipeline (подробности в логе); 2 — процессу
        // переданы неверные аргументы ИЛИ «python» не установлен
        // (Windows Store-stub так же завершается); 9009 — команда не найдена.
        const hint =
            code === 2
                ? " — проверьте, что Python установлен (python --version), либо пересоберите pipeline.exe"
                : code === 9009
                    ? " — команда не найдена, проверьте установку"
                    : "";
        ensureAlignStatusOnFailure(
            trackId,
            `Выравнивание завершилось с ошибкой (код ${code})${hint}`,
        );
    });
    child.unref();
    return "started";
}