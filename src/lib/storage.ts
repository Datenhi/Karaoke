import fs from "node:fs/promises";
import path from "node:path";
import type { PipelineStatus } from "./types";


export const STORAGE_ROOT = process.env.KARAOKE_STORAGE_ROOT
    ? path.resolve(process.env.KARAOKE_STORAGE_ROOT)
    : path.join(process.cwd(), "storage");
export const TRACKS_ROOT = path.join(STORAGE_ROOT, "tracks");

export const FILES = {
    source: "source.wav",
    instrumental: "instrumental.mp3",
    instrumentalWav: "instrumental.wav",
    vocals: "vocals.mp3",
    vocalsWav: "vocals.wav",
    pitch: "pitch.json",
    peaks: "peaks.json",
    status: "status.json",
    result: "result.json",
    lyricsInput: "lyrics.json",
    alignment: "alignment.json",
    alignStatus: "align_status.json",
} as const;

export async function ensureDirs(): Promise<void> {
    await fs.mkdir(TRACKS_ROOT, { recursive: true });
}

export function trackDir(id: string): string {
    return path.join(TRACKS_ROOT, id);
}

export async function fileExists(p: string): Promise<boolean> {
    try {
        await fs.access(p);
        return true;
    } catch {
        return false;
    }
}

async function readJson<T>(p: string): Promise<T | null> {
    try {
        const raw = await fs.readFile(p, "utf-8");
        return JSON.parse(raw) as T;
    } catch {
        return null;
    }
}

/** Прогресс пайплайна (stage/progress) или null, если ещё не начинался */
export async function readStatus(id: string): Promise<PipelineStatus | null> {
    return readJson<PipelineStatus>(path.join(trackDir(id), FILES.status));
}

/** Итог пайплайна: { ok: true, mode, durationSec, warning } | { ok: false, error } | null */
export type PipelineResult =
    | { ok: true; mode?: "ai" | "dsp" | null; durationSec?: number | null; warning?: string | null }
    | { ok: false; error?: string }
    | null;

export async function readResult(id: string): Promise<PipelineResult> {
    return readJson<PipelineResult>(path.join(trackDir(id), FILES.result));
}

export async function removeTrackDir(id: string): Promise<void> {
    await fs.rm(trackDir(id), { recursive: true, force: true });
}

export async function readTrackJson<T>(id: string, file: string): Promise<T | null> {
    return readJson<T>(path.join(trackDir(id), file));
}

/** Путь к python/pipeline.py. Standalone-сервер (node .next/standalone/server.js)
 *  делает process.chdir(.next/standalone), поэтому в этом случае python/
 *  лежит двумя уровнями выше. Переопределяется переменной KARAOKE_PIPELINE_SCRIPT. */
export function pipelineScriptPath(): string {
    const custom = process.env.KARAOKE_PIPELINE_SCRIPT;
    if (custom) return path.resolve(custom);
    const cwd = process.cwd();
    if (path.basename(cwd) === "standalone") {
        return path.join(cwd, "..", "..", "python", "pipeline.py");
    }
    return path.join(cwd, "python", "pipeline.py");
}