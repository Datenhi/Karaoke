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

console.log("[prepare] 1/5  Копирую Next-сервер (.next/standalone) ...");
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

console.log("[prepare] 2/5  Копирую модель MDX-Net (64 МБ) ...");
rm(path.join(RES, "models"));
fs.mkdirSync(path.join(RES, "models"), { recursive: true });
fs.copyFileSync(
    path.join(ROOT, "storage", "models", MODEL),
    path.join(RES, "models", MODEL)
);

console.log("[prepare] 3/5  Создаю пустую базу SQLite ...");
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

console.log("[prepare] 4/5  Проверяю pipeline ...");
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
        "               cd python && pyinstaller --noconfirm --clean --onedir --collect-all onnxruntime --collect-all soundfile pipeline.py"
    );
    fail("без pipeline.exe продолжать нельзя (разделение треков работать не будет)");
}

console.log("[prepare] 5/5  Проверяю ffmpeg ...");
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