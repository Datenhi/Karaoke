const { app, BrowserWindow, Menu, session } = require("electron");
const { spawn } = require("node:child_process");
const net = require("node:net");
const http = require("node:http");
const fs = require("node:fs");
const path = require("node:path");

const IS_PACKAGED = app.isPackaged;
// ----------------------------------------------------------------------------
// Журнал: в упакованном .exe консоли нет, поэтому всё пишем в файл
// %APPDATA%/karaoke-studio/logs/app.log — он нужен для диагностики.
// ----------------------------------------------------------------------------
const LOG_MAX_BYTES = 5 * 1024 * 1024; // при превышении старый журнал rotate'ится
let logStream = null;

function log(line) {
    const stamp = new Date().toISOString();
    const msg = `[${stamp}] ${line}`;
    if (logStream) logStream.write(msg + "\n");
    if (process.stdout) process.stdout.write(msg + "\n");
}

function initLogging() {
    try {
        const dir = path.join(app.getPath("userData"), "logs");
        fs.mkdirSync(dir, { recursive: true });
        const file = path.join(dir, "app.log");
        try {
            const size = fs.statSync(file).size;
            if (size > LOG_MAX_BYTES) {
                fs.copyFileSync(file, file + ".old");
                fs.rmSync(file);
            }
        } catch {
            /* файла ещё нет — ок */
        }
        logStream = fs.createWriteStream(file, { flags: "a" });
        logStream.on("error", () => {
            logStream = null; // диск недоступен — работаем без журнала
        });
    } catch {
        logStream = null;
    }
    log("=== запуск приложения ===");
    log(`версия ${app.getVersion()} · packaged=${IS_PACKAGED} · electron ${process.versions.electron} · node ${process.versions.node}`);
    log(`userData: ${app.getPath("userData")}`);
}

const RESOURCES = IS_PACKAGED
    ? process.resourcesPath
    : path.join(__dirname, "..", "desktop-resources");

const SERVER_JS = path.join(RESOURCES, "server", "server.js");
const FFMPEG_DIR = path.join(RESOURCES, "bin");
const MODEL_PATH = path.join(RESOURCES, "models", "UVR-MDX-NET-Inst_HQ_3.onnx");
const DB_TEMPLATE = path.join(RESOURCES, "db", "karaoke.db");
/** Локальная модель faster-whisper для пословного выравнивания текста
 *  (кладёт desktop/prepare.js). Если её нет — pipeline при первом выравнивании
 *  попробует скачать из интернета, офлайн это закончится ошибкой. */
const WHISPER_DIR = path.join(RESOURCES, "models", "whisper-base");

/** pipeline.exe (Windows) или pipeline (macOS/Linux) из ресурсов. */
function pipelineCommand() {
    const exe = path.join(RESOURCES, "pipeline", "pipeline.exe");
    const bin = path.join(RESOURCES, "pipeline", "pipeline");
    return fs.existsSync(exe) ? exe : bin;
}

let serverChild = null;
let mainWindow = null;
let splashWindow = null;

/** Иконка окна в режиме разработки; в упакованном .exe иконка уже вшита
 *  electron-builder'ом (desktop/build/icon.ico), файла рядом нет. */
const ICON_PNG = path.join(__dirname, "build", "icon.png");
const windowIcon = fs.existsSync(ICON_PNG) ? { icon: ICON_PNG } : {};

function freePort() {
    return new Promise((resolve, reject) => {
        const srv = net.createServer();
        srv.on("error", reject);
        srv.listen(0, "127.0.0.1", () => {
            const port = srv.address().port;
            srv.close(() => resolve(port));
        });
    });
}

function httpOk(url) {
    return new Promise((resolve) => {
        const req = http.get(url, (res) => {
            res.resume();
            resolve(res.statusCode !== undefined && res.statusCode < 500);
        });
        req.on("error", () => resolve(false));
        req.setTimeout(1500, () => {
            req.destroy();
            resolve(false);
        });
    });
}

async function waitForServer(url, timeoutMs = 60000) {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
        if (await httpOk(`${url}/api/tracks`)) return true;
        await new Promise((r) => setTimeout(r, 150));
    }
    return false;
}

/** Данные пользователя: %APPDATA%/karaoke-studio/storage (+ БД при первом запуске). */
function prepareUserData() {
    const storageDir = path.join(app.getPath("userData"), "storage");
    fs.mkdirSync(path.join(storageDir, "tracks"), { recursive: true });
    const dbPath = path.join(storageDir, "karaoke.db");
    if (!fs.existsSync(dbPath) && fs.existsSync(DB_TEMPLATE)) {
        fs.copyFileSync(DB_TEMPLATE, dbPath);
    }
    return { storageDir, dbPath };
}


async function startServer() {
    if (!fs.existsSync(SERVER_JS)) {
        throw new Error(
            `Не найден ${SERVER_JS}.\n` +
            "Сначала выполните в корне проекта: npm install && npm run build,\n" +
            "затем: node desktop/prepare.js"
        );
    }

    const port = await freePort();
    const { storageDir, dbPath } = prepareUserData();
    log(`сервер: порт ${port}, база ${dbPath}`);
    log(`хранилище: ${storageDir}`);
    log(`pipeline: ${pipelineCommand()}`);

    const env = {
        ...process.env,
        ELECTRON_RUN_AS_NODE: "1",
        NODE_ENV: "production",
        PORT: String(port),
        HOSTNAME: "127.0.0.1",
        DATABASE_URL: "file:" + dbPath.replace(/\\/g, "/"),
        KARAOKE_STORAGE_ROOT: storageDir,
        KARAOKE_PIPELINE_CMD: pipelineCommand(),
        KARAOKE_MODEL_PATH: MODEL_PATH,
        // локальная модель распознавания — без скачивания из интернета
        ...(fs.existsSync(path.join(WHISPER_DIR, "model.bin"))
            ? { KARAOKE_WHISPER_MODEL: WHISPER_DIR }
            : {}),
        PATH: FFMPEG_DIR + path.delimiter + (process.env.PATH || ""),
    };

    serverChild = spawn(process.execPath, [SERVER_JS], { env });
    serverChild.stdout.on("data", (d) => process.stdout.write(`[srv] ${d}`));
    serverChild.stderr.on("data", (d) => process.stderr.write(`[srv] ${d}`));
    serverChild.on("exit", (code) => {
        if (code) console.error(`Сервер остановился (код ${code})`);
    });

    return `http://127.0.0.1:${port}`;
}

function createWindow(url) {
    mainWindow = new BrowserWindow({
        width: 1280,
        height: 840,
        minWidth: 980,
        minHeight: 640,
        backgroundColor: "#171310",
        show: false,
        autoHideMenuBar: true,
        title: "Караоке Студия",
        ...windowIcon,
        webPreferences: {
            contextIsolation: true,
            nodeIntegration: false,
        },
    });
    mainWindow.once("ready-to-show", () => mainWindow.show());
    mainWindow.loadURL(url);
    mainWindow.on("closed", () => {
        mainWindow = null;
    });
}

function createSplash() {
    splashWindow = new BrowserWindow({
        width: 460,
        height: 300,
        frame: false,
        resizable: false,
        minimizable: false,
        maximizable: false,
        center: true,
        show: true,
        backgroundColor: "#171310", // фон приложения — окно не мигает белым
        autoHideMenuBar: true,
        ...windowIcon,
        webPreferences: { contextIsolation: true, nodeIntegration: false },
    });
    splashWindow.loadFile(path.join(__dirname, "splash.html"));
    splashWindow.on("closed", () => {
        splashWindow = null;
        if (!mainWindow) app.quit(); // заставку закрыли до готовности — выходим
    });
}

if (!app.requestSingleInstanceLock()) {
    app.quit();
} else {
    app.on("second-instance", () => {
        if (mainWindow) {
            if (mainWindow.isMinimized()) mainWindow.restore();
            mainWindow.focus();
        }
    });

    app.whenReady().then(async () => {
        Menu.setApplicationMenu(null);
        initLogging();

        session.defaultSession.setPermissionRequestHandler(
            (_wc, permission, callback) => {
                callback(permission === "media" || permission === "fullscreen");
            }
        );

        createSplash();

        const t0 = Date.now();
        let url;
        try {
            url = await startServer();
        } catch (e) {
            log(`ОШИБКА запуска сервера: ${e.message}`);
            dialog.showErrorBox(
                "Караоке Студия — ошибка запуска",
                `${e.message}\n\nПодробности: ${path.join(app.getPath("userData"), "logs", "app.log")}`
            );
            app.quit();
            return;
        }
        const ready = await waitForServer(url);
        if (!ready) {
            log("СЕРВЕР НЕ ОТВЕТИЛ ЗА 60 С — открываю окно как есть");
        }
        log(`сервер готов за ${((Date.now() - t0) / 1000).toFixed(1)} с: ${url}`);


        createWindow(url);
        if (splashWindow) {
            splashWindow.destroy();
            splashWindow = null;
        }

        app.on("activate", () => {
            if (BrowserWindow.getAllWindows().length === 0) createWindow(url);
        });
    });

    app.on("window-all-closed", () => {
        app.quit();
    });

    app.on("will-quit", () => {
        if (serverChild) serverChild.kill();
        log("=== выход ===");
        if (logStream) logStream.end();
    });
}