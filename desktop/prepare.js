const fs = require("node:fs");
const path = require("node:path");
const { execSync } = require("node:child_process");

const ROOT = path.join(__dirname, "..");
const STANDALONE = path.join(ROOT, ".next", "standalone");
const SRC_STATIC = path.join(ROOT, ".next", "static");
const RES = path.join(ROOT, "desktop-resources");

const MODEL = "UVR-MDX-NET-Inst_HQ_3.onnx";

function rm(p) {
    fs.rmSync(p, { recursive: true, force: true });
}

function cp(from, to) {
    fs.cpSync(from, to, { recursive: true });
}

function fail(msg) {
    console.error("\x1b[31m[prepare] ОШИБКА:\x1b[0m " + msg);
    process.exit(1);
}

if (!fs.existsSync(path.join(STANDALONE, "server.js"))) {
    fail(
        "нет .next/standalone/server.js — сначала выполните в корне проекта:\n" +
        "        npm install && npm run build"
    );
}

console.log("[prepare] 1/6  Копирую Next-сервер (.next/standalone) ...");
rm(path.join(RES, "server"));
cp(STANDALONE, path.join(RES, "server"));

if (fs.existsSync(path.join(RES, "server", "desktop-resources"))) {
    rm(path.join(RES, "server"));
    fail(
        "В .next/standalone попала копия desktop-resources (рекурсивное вложение).\n" +
        "        Причина — динамические fs-вызовы без /*turbopackIgnore: true*/.\n" +
        "        Выполните: rmdir /s /q .next && npm run build, затем снова node desktop/prepare.js"
    );
}


cp(SRC_STATIC, path.join(RES, "server", ".next", "static"));
const PUBLIC = path.join(ROOT, "public");
if (fs.existsSync(PUBLIC)) cp(PUBLIC, path.join(RES, "server", "public"));

for (const pkg of ["@prisma", ".prisma"]) {
    const from = path.join(ROOT, "node_modules", pkg);
    if (fs.existsSync(from)) cp(from, path.join(RES, "server", "node_modules", pkg));
}

console.log("[prepare] 2/6  Копирую модель MDX-Net (64 МБ) ...");
fs.mkdirSync(path.join(RES, "models"), { recursive: true });
fs.copyFileSync(
    path.join(ROOT, "storage", "models", MODEL),
    path.join(RES, "models", MODEL)
);

console.log("[prepare] 3/6  Создаю пустую базу SQLite ...");
rm(path.join(RES, "db"));
fs.mkdirSync(path.join(RES, "db"), { recursive: true });
const dbFile = path.join(RES, "db", "karaoke.db");
try {
    execSync("npx prisma db push --skip-generate", {
        cwd: ROOT,
        stdio: "inherit",
        env: { ...process.env, DATABASE_URL: "file:" + dbFile.replace(/\\/g, "/") },
    });
} catch {
    const existing = path.join(ROOT, "storage", "karaoke.db");
    if (fs.existsSync(existing)) {
        fs.copyFileSync(existing, dbFile);
        console.warn("[prepare]      prisma db push не удался — взял storage/karaoke.db");
    } else {
        fail("не удалось создать karaoke.db (npx prisma db push)");
    }
}

console.log("[prepare] 4/6  Проверяю pipeline ...");
const pyiOut = path.join(ROOT, "python", "dist", "pipeline");
const target = path.join(RES, "pipeline");
const havePipeline =
    fs.existsSync(path.join(target, "pipeline.exe")) ||
    fs.existsSync(path.join(target, "pipeline"));
if (fs.existsSync(pyiOut)) {
    rm(target);
    cp(pyiOut, target);
    console.log("[prepare]      pipeline скопирован из python/dist/pipeline");
} else if (!havePipeline) {
    console.warn(
        "\x1b[33m[prepare] ВНИМАНИЕ:\x1b[0m pipeline не собран (нет python/dist/pipeline)."
    );
    console.warn("             Соберите на Windows:");
    console.warn("               pip install -r requirements.txt pyinstaller");
    console.warn(
        "               cd python && pyinstaller --noconfirm --clean --onedir --collect-all onnxruntime --collect-all soundfile --collect-all faster_whisper --collect-all ctranslate2 pipeline.py"
    );
    fail("без pipeline.exe продолжать нельзя (разделение треков работать не будет)");
}

// ----------------------------------------------------------------------------
// 5. Модель распознавания вокала faster-whisper (пословное выравнивание).
// В пайплайн она НЕ вшита — кладём отдельными файлами в models/whisper-base
// и передаём путь через KARAOKE_WHISPER_MODEL (desktop/main.js), чтобы
// выравнивание работало офлайн, без скачивания из интернета.
// ----------------------------------------------------------------------------
console.log("[prepare] 5/6  Проверяю модель распознавания вокала (whisper-base) ...");
const WHISPER_FILES = ["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"];
const whisperRes = path.join(RES, "models", "whisper-base");

function whisperReady(dir) {
    return dir && fs.existsSync(path.join(dir, "model.bin")) &&
        WHISPER_FILES.every((f) => fs.existsSync(path.join(dir, f)));
}

function bundleWhisperFromCache() {
    // локальный кэш HuggingFace (после первого запуска с интернетом)
    const home = process.env.USERPROFILE || process.env.HOME || "";
    const hubDirs = [
        path.join(home, ".cache", "huggingface", "hub"),
        path.join(home, "AppData", "Local", "huggingface", "hub"),
    ];
    for (const hub of hubDirs) {
        const snaps = path.join(hub, "models--Systran--faster-whisper-base", "snapshots");
        if (!fs.existsSync(snaps)) continue;
        for (const name of fs.readdirSync(snaps)) {
            const snap = path.join(snaps, name);
            if (!whisperReady(snap)) continue;
            rm(whisperRes);
            fs.mkdirSync(whisperRes, { recursive: true });
            for (const f of fs.readdirSync(snap)) {
                fs.copyFileSync(path.join(snap, f), path.join(whisperRes, f));
            }
            console.log("[prepare]      whisper-base скопирован из кэша HuggingFace");
            return true;
        }
    }
    return false;
}

function bundleWhisperByDownload() {
    // Windows 10+ и macOS/Linux имеют curl — качаем файлы напрямую с HF
    try {
        execSync("curl --version", { stdio: "ignore" });
    } catch {
        return false;
    }
    const base = "https://huggingface.co/Systran/faster-whisper-base/resolve/main";
    rm(whisperRes);
    fs.mkdirSync(whisperRes, { recursive: true });
    try {
        for (const f of WHISPER_FILES) {
            execSync(`curl -L --fail -o "${path.join(whisperRes, f)}" ${base}/${f}`, {
                stdio: "ignore",
            });
        }
        console.log("[prepare]      whisper-base скачан с huggingface.co");
        return true;
    } catch {
        rm(whisperRes);
        return false;
    }
}

if (whisperReady(whisperRes)) {
    console.log("[prepare]      whisper-base уже на месте");
} else if (bundleWhisperFromCache()) {
    // ок — из кэша
} else if (bundleWhisperByDownload()) {
    // ок — скачали
} else {
    console.warn(
        "\x1b[33m[prepare] ВНИМАНИЕ:\x1b[0m модель whisper-base не найдена: пословное выравнивание текста"
    );
    console.warn("             потребует интернет при первом запуске (скачает ~145 МБ с huggingface.co).");
    console.warn("             Чтобы собрать офлайн-версию, выполните один раз с интернетом:");
    console.warn("               python -c \"from faster_whisper import WhisperModel; WhisperModel('base', device='cpu', compute_type='int8')\"");
    console.warn("             и запустите node desktop/prepare.js снова (модель возьмётся из кэша).");
}

console.log("[prepare] 6/6  Проверяю ffmpeg ...");
const ffmpegName = process.platform === "win32" ? "ffmpeg.exe" : "ffmpeg";
const ffmpegPath = path.join(RES, "bin", ffmpegName);
if (!fs.existsSync(ffmpegPath)) {
    console.warn("\x1b[33m[prepare] ВНИМАНИЕ:\x1b[0m ffmpeg не найден: " + ffmpegPath);
    console.warn("             Windows: скачайте https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip");
    console.warn("             и положите bin/ffmpeg.exe в desktop-resources/bin/");
    fail("без ffmpeg продолжать нельзя (кодирование mp3 работать не будет)");
}

console.log("[prepare] Готово: desktop-resources/ собран");
console.log("[prepare] Дальше:  cd desktop && npm install && npm run dist");