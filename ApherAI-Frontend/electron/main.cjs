const { app, BrowserWindow } = require("electron");
const { spawn } = require("child_process");
const path = require("path");
const http = require("http");

let mainWindow;
let djangoProcess;

const isDev = process.env.ELECTRON_DEV === "1";

const FRONTEND_URL = "http://localhost:5173";
const BACKEND_URL = "http://127.0.0.1:8000";

function waitForUrl(url, timeoutMs = 60000) {
  const startedAt = Date.now();

  return new Promise((resolve, reject) => {
    const check = () => {
      const req = http.get(url, (res) => {
        res.resume();
        resolve(true);
      });

      req.on("error", () => {
        if (Date.now() - startedAt > timeoutMs) {
          reject(new Error(`Timed out waiting for ${url}`));
        } else {
          setTimeout(check, 1000);
        }
      });

      req.setTimeout(3000, () => {
        req.destroy();
      });
    };

    check();
  });
}

function startDjangoBackend() {
  const backendPath = app.isPackaged
    ? path.join(process.resourcesPath, "backend", "backend.exe")
    : path.resolve(
        __dirname,
        "..",
        "..",
        "ApherAI_Backend",
        "dist",
        "backend",
        "backend.exe"
      );

  djangoProcess = spawn(
    backendPath,
    ["runserver", "127.0.0.1:8000", "--noreload"],
    {
      cwd: path.dirname(backendPath),
      shell: false,
      windowsHide: true,
    }
  );

  djangoProcess.stdout.on("data", (data) => {
    console.log(`[django] ${data}`);
  });

  djangoProcess.stderr.on("data", (data) => {
    console.error(`[django error] ${data}`);
  });

  djangoProcess.on("exit", (code) => {
    console.log(`[django] exited with code ${code}`);
  });
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1400,
    height: 900,
    minWidth: 1100,
    minHeight: 700,
    title: "ApherAI Pro",
    icon: path.join(__dirname, "..", "build", "icon.ico"),
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  if (isDev) {
    mainWindow.loadURL(FRONTEND_URL);
  } else {
    mainWindow.loadFile(path.join(__dirname, "..", "dist", "index.html"));
  }

  mainWindow.on("closed", () => {
    mainWindow = null;
  });
}

function stopDjangoBackend() {
  if (djangoProcess && !djangoProcess.killed) {
    djangoProcess.kill();
    djangoProcess = null;
  }
}

app.whenReady().then(async () => {
  startDjangoBackend();

  try {
    await waitForUrl(BACKEND_URL, 60000);
    createWindow();
  } catch (err) {
    console.error(err);
    createWindow();
  }
});

app.on("before-quit", () => {
  stopDjangoBackend();
});

app.on("window-all-closed", () => {
  stopDjangoBackend();

  if (process.platform !== "darwin") {
    app.quit();
  }
});

app.on("activate", () => {
  if (mainWindow === null) {
    createWindow();
  }
});