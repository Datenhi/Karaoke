import { spawn } from "node:child_process";
import fs from "node:fs/promises";
import path from "node:path";
import { trackDir, FILES, fileExists } from "./storage";

/** Интерпретатор Python с numpy/scipy/soundfile + onnxruntime (MDX-Net).
 *  Задаётся через KARAOKE_PYTHON; по умолчанию — системный python3.
 *  Если нейросетевые зависимости недоступны, пайплайн сам уйдёт в DSP-фолбэк. */
const PYTHON = process.env.KARAOKE_PYTHON || "python3";

const PIPELINE_SCRIPT = path.join(process.cwd(), "python", "pipeline.py");

/** Если пайплайн умер, не оставив result.json, — пишем его сами:
 *  иначе трек навсегда зависнет в статусе «обрабатывается». */
function ensureResultOnFailure(trackId: string, error: string) {
    const resultPath = path.join(trackDir(trackId), FILES.result);
    // небольшая пауза: процесс мог дописать файл в момент выхода
    setTimeout(() => {
        fileExists(resultPath)
            .then((exists) => {
                if (exists) return; // пайплайн успел записать свой итог — не трогаем
                return fs.writeFile(resultPath, JSON.stringify({ ok: false, error }), "utf-8");
            })
            .catch(() => {});
    }, 1500);
}

/**
 * Запускает серверный пайплайн обработки трека (отделение минуса, анализ
 * мелодии, кодирование mp3) в detached-процессе. Пайплайн сам пишет прогресс
 * в storage/tracks/<id>/status.json и итог в result.json.
 *
 * В десктоп-сборке Electron подставляет KARAOKE_PIPELINE_CMD — путь к
 * pipeline.exe, скомпилированному PyInstaller (аргументы те же: <trackId>).
 */
export function startPipeline(trackId: string): void {
    const command = process.env.KARAOKE_PIPELINE_CMD;
    const child = command
        ? spawn(command, [trackId], {
            cwd: trackDir(trackId),
            detached: true,
            stdio: "ignore",
        })
        : spawn(PYTHON, [PIPELINE_SCRIPT, trackId], {
            cwd: trackDir(trackId),
            detached: true,
            stdio: "ignore",
            env: { ...process.env, PYTHONUNBUFFERED: "1" },
        });
    child.on("error", (e) => {
        console.error("pipeline spawn failed:", e);
        ensureResultOnFailure(trackId, `Не удалось запустить обработчик: ${e.message}`);
    });
    child.on("exit", (code) => {
        if (code === 0) return;
        console.error(`pipeline exited with code ${code}`);
        ensureResultOnFailure(
            trackId,
            code === null
                ? "Обработчик был прерван (процесс снят)"
                : `Обработчик завершился с ошибкой (код ${code})`,
        );
    });
    child.unref();
}