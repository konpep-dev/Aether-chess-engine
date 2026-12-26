// Aether 1.0 Flash - training GUI (Win32 GDI, no dependencies)
// Live training dashboard: presets (Low/Mid/High/Custom), config, live metrics,
// log tail, info panel, Start/Stop, optional self-play + HTML report regeneration.
// Build: g++ -O2 -std=c++17 -mwindows -DUNICODE -D_UNICODE -o train_gui.exe train_gui.cpp -lgdi32 -luser32

#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#include <windows.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int IDC_START = 1001;
constexpr int IDC_STOP = 1002;
constexpr int IDC_SELF = 1003;
constexpr int IDC_CHK_SELF = 1004;
constexpr int IDC_CHK_PLOT = 1005;
constexpr int IDC_LOW = 1010;
constexpr int IDC_MID = 1011;
constexpr int IDC_HIGH = 1012;
constexpr int IDC_CUSTOM = 1013;

constexpr int CLIENT_W = 920;
constexpr int CLIENT_H = 860;

HWND g_hwnd = nullptr;
HWND hGames = nullptr, hPlies = nullptr, hEpochs = nullptr, hBatch = nullptr;
HWND hThreads = nullptr, hLR = nullptr, hLRMin = nullptr, hWD = nullptr;
HWND hChkSelf = nullptr, hChkPlot = nullptr;
HWND hBtnStart = nullptr, hBtnStop = nullptr, hBtnSelf = nullptr;
HWND hBtnLow = nullptr, hBtnMid = nullptr, hBtnHigh = nullptr, hBtnCustom = nullptr;
HWND hMetrics = nullptr, hLog = nullptr, hStatus = nullptr, hInfo = nullptr;

HFONT g_fontUI = nullptr;
HFONT g_fontSmall = nullptr;
HFONT g_fontMono = nullptr;

PROCESS_INFORMATION g_pi{};
bool g_running = false;
int g_phase = 0;            // 0 idle, 1 training, 2 post/self-play
bool g_afterTraining = false;
ULONGLONG g_startTick = 0;
int iGames = 2000, iPlys = 100, iEpochs = 14, iBatch = 64, iThreads = 0;
float fLR = 0.003f, fLRMin = 0.0001f, fWD = 0.0001f;
std::string g_preset = "Mid";
std::string g_cfgText;
std::string g_lastLog;
std::string g_lastMetrics;
std::string g_lastInfo;
int g_lastExit = -1;
bool g_autoMode = false;

std::string readFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::vector<std::string> splitLines(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == '\n') {
            if (!cur.empty() && cur.back() == '\r') cur.pop_back();
            out.push_back(cur);
            cur.clear();
        } else {
            cur += c;
        }
    }
    if (!cur.empty()) {
        if (cur.back() == '\r') cur.pop_back();
        out.push_back(cur);
    }
    return out;
}

std::vector<std::string> splitComma(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == ',') {
            out.push_back(cur);
            cur.clear();
        } else {
            cur += c;
        }
    }
    out.push_back(cur);
    return out;
}

int readInt(HWND ed, int def) {
    char buf[64] = {0};
    GetWindowTextA(ed, buf, 64);
    int v = std::atoi(buf);
    return v > 0 ? v : def;
}

float readFloat(HWND ed, float def) {
    char buf[64] = {0};
    GetWindowTextA(ed, buf, 64);
    float v = static_cast<float>(std::atof(buf));
    return v > 0.0f ? v : def;
}

void setStatus(const std::string& s) {
    if (hStatus) SetWindowTextA(hStatus, s.c_str());
}

void setRunningUI(bool running) {
    EnableWindow(hBtnStart, !running);
    EnableWindow(hBtnStop, running);
    EnableWindow(hBtnSelf, !running);
    EnableWindow(hBtnLow, !running);
    EnableWindow(hBtnMid, !running);
    EnableWindow(hBtnHigh, !running);
    EnableWindow(hBtnCustom, !running);
}

bool spawnChild(const std::string& cmdLine) {
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::string cmd = cmdLine;
    if (!CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) {
        return false;
    }
    CloseHandle(pi.hThread);
    g_pi = pi;
    return true;
}

std::string buildMetrics() {
    std::string out = g_cfgText + "\n\n";
    std::string csv = readFile("training_log.csv");
    auto lines = splitLines(csv);
    if (lines.size() > 1) {
        out += "epoch   lr       trainLoss valLoss  valMAE  batches  time_s\n";
        int start = static_cast<int>(lines.size()) - 26;
        if (start < 1) start = 1;
        for (int i = start; i < static_cast<int>(lines.size()); ++i) {
            auto f = splitComma(lines[i]);
            if (f.size() < 10) continue;
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%5s %9s %9s %8s %8s %9s %8s\n",
                          f[0].c_str(), f[1].c_str(), f[2].c_str(), f[4].c_str(),
                          f[5].c_str(), f[6].c_str(), f[9].c_str());
            out += buf;
        }
    } else {
        out += "waiting for training_log.csv...\n";
    }
    return out;
}

std::string buildLog() {
    std::string log = readFile("train_run.log");
    if (log.size() > 120000) log = log.substr(log.size() - 120000);
    auto lines = splitLines(log);
    const int maxLines = 220;
    if (static_cast<int>(lines.size()) > maxLines)
        lines.erase(lines.begin(), lines.end() - maxLines);
    std::string out;
    for (const auto& l : lines) out += l + "\n";
    return out;
}

std::string buildInfo() {
    std::string s = "Aether 1.0 Flash - training info\n";
    s += "Model: AetherNet 768-128-64-1 (ReLU), ~106,753 params | distills classical eval (cp -> pawns)\n";
    s += "Preset: " + g_preset + " | " + std::to_string(iGames) + " games x " + std::to_string(iPlys) +
         " plies, " + std::to_string(iEpochs) + " epochs, batch " + std::to_string(iBatch) +
         ", threads " + (iThreads > 0 ? std::to_string(iThreads) : "auto") +
         ", lr " + std::to_string(fLR) + " -> " + std::to_string(fLRMin) +
         ", wd " + std::to_string(fWD) + "\n";
    long long est = 1LL * iGames * std::max(0, iPlys - 2);
    s += "Dataset (est.): ~" + std::to_string(est) + " positions (~90% train / 10% val)\n";

    std::string csv = readFile("training_log.csv");
    auto lines = splitLines(csv);
    if (lines.size() > 1) {
        double best = 1e300;
        int bestEp = 0;
        double lastTrain = 0.0;
        double prevSec = 0.0, lastSec = 0.0;
        int lastEp = 0;
        for (int i = 1; i < static_cast<int>(lines.size()); ++i) {
            auto f = splitComma(lines[i]);
            if (f.size() < 10) continue;
            double vr = std::atof(f[4].c_str());
            if (vr < best) {
                best = vr;
                bestEp = std::atoi(f[0].c_str());
            }
            lastTrain = std::atof(f[2].c_str());
            double sec = std::atof(f[9].c_str());
            lastSec = sec;
            lastEp = std::atoi(f[0].c_str());
            prevSec = sec;
        }
        double epochSec = lastSec - (lines.size() > 2 ? prevSec : 0.0);
        s += "Progress: " + std::to_string(lastEp) + "/" + std::to_string(iEpochs) +
             " epochs | loss (RMSE cp): train " + std::to_string(lastTrain) +
             " | val " + std::to_string(best) + " best (epoch " + std::to_string(bestEp) + ")\n";
        if (lastSec > 0)
            s += "Elapsed: " + std::to_string(static_cast<int>(lastSec)) +
                 " s | last epoch: " + std::to_string(static_cast<int>(epochSec)) + " s\n";
        if (g_pi.hProcess && epochSec > 0.0) {
            double remain = static_cast<double>(iEpochs - lastEp) * epochSec;
            s += "ETA: ~" + std::to_string(static_cast<int>(remain / 60.0)) + " min\n";
        }
    } else {
        s += "Progress: waiting for first epoch...\n";
    }
    s += "Outputs: aether_nn_weights.hpp | plots/*.png | aether_report.html | data/selfplay.csv\n";
    s += "Tip: Low = quick check, Mid = strong, High = max strength. Self-play + report run after training.\n";
    return s;
}

void refresh() {
    std::string metrics = buildMetrics();
    if (metrics != g_lastMetrics) {
        g_lastMetrics = metrics;
        SetWindowTextA(hMetrics, metrics.c_str());
    }

    std::string log = buildLog();
    if (log != g_lastLog) {
        g_lastLog = log;
        SetWindowTextA(hLog, log.c_str());
        SendMessageA(hLog, EM_SETSEL, -1, -1);
        SendMessageA(hLog, EM_SCROLLCARET, 0, 0);
    }

    std::string info = buildInfo();
    if (info != g_lastInfo) {
        g_lastInfo = info;
        SetWindowTextA(hInfo, info.c_str());
    }

    if (g_pi.hProcess) {
        if (WaitForSingleObject(g_pi.hProcess, 0) == WAIT_OBJECT_0) {
            DWORD code = 0;
            GetExitCodeProcess(g_pi.hProcess, &code);
            g_lastExit = static_cast<int>(code);
            CloseHandle(g_pi.hProcess);
            g_pi.hProcess = nullptr;
            g_running = false;

            if (g_phase == 1) {
                bool doSelf = static_cast<bool>(SendMessageA(hChkSelf, BM_GETCHECK, 0, 0));
                bool doPlot = static_cast<bool>(SendMessageA(hChkPlot, BM_GETCHECK, 0, 0));
                if (doSelf || doPlot) {
                    setStatus("Training finished (exit " + std::to_string(code) +
                              "). Starting self-play / report regeneration...");
                    std::string post = "cmd /c ";
                    if (doSelf)
                        post += "selfplay.exe 20 120 80 >> train_run.log 2>&1 & ";
                    if (doPlot)
                        post += "python plot_training.py " + std::to_string(iGames) + " " +
                                std::to_string(iPlys) + " " + std::to_string(iEpochs) +
                                " >> train_run.log 2>&1";
                    if (spawnChild(post)) {
                        g_phase = 2;
                        g_afterTraining = doSelf || doPlot;
                        g_startTick = GetTickCount64();
                        setStatus("Post-processing: self-play + HTML report...");
                    } else {
                        g_phase = 0;
                        setRunningUI(false);
                        setStatus("Training finished (exit " + std::to_string(code) +
                                  ") but post-processing failed to start.");
                    }
                } else {
                    g_phase = 0;
                    setRunningUI(false);
                    setStatus("Training finished (exit " + std::to_string(code) + ").");
                }
            } else if (g_phase == 2) {
                g_phase = 0;
                setRunningUI(false);
                if (g_afterTraining)
                    setStatus("Done: training + post-processing (exit " +
                              std::to_string(code) + ").");
                else
                    setStatus("Self-play complete (exit " + std::to_string(code) +
                              "). Data in data/selfplay.csv");
            }
        }
    }

    std::string status;
    if (g_pi.hProcess) {
        double el = static_cast<double>(GetTickCount64() - g_startTick) / 1000.0;
        std::string csv = readFile("training_log.csv");
        auto lines = splitLines(csv);
        std::string epochInfo = "";
        if (lines.size() > 1) {
            auto f = splitComma(lines.back());
            if (f.size() >= 6)
                epochInfo = "  |  epoch " + f[0] + "/" + std::to_string(iEpochs) +
                            "  val RMSE " + f[4] + " cp";
        }
        if (g_phase == 2)
            status = "POST-PROCESSING" + epochInfo + "  |  elapsed " +
                     std::to_string(static_cast<int>(el)) + "s";
        else
            status = "RUNNING" + epochInfo + "  |  elapsed " +
                     std::to_string(static_cast<int>(el)) + "s";
    } else if (g_lastExit >= 0) {
        status = "Idle. Last exit code: " + std::to_string(g_lastExit);
    } else {
        status = "Idle. Press Start to train.";
    }
    setStatus(status);
}

void applyPreset(int idx) {
    auto set = [](HWND ed, const char* v) { if (ed) SetWindowTextA(ed, v); };
    if (idx == 0) {
        set(hGames, "2000"); set(hPlies, "100"); set(hEpochs, "14"); set(hBatch, "64");
        set(hThreads, "0"); set(hLR, "0.003"); set(hLRMin, "0.0001"); set(hWD, "0.0001");
        g_preset = "Low";
    } else if (idx == 1) {
        set(hGames, "6000"); set(hPlies, "120"); set(hEpochs, "24"); set(hBatch, "64");
        set(hThreads, "0"); set(hLR, "0.003"); set(hLRMin, "0.0001"); set(hWD, "0.0001");
        g_preset = "Mid";
    } else if (idx == 2) {
        set(hGames, "10000"); set(hPlies, "150"); set(hEpochs, "30"); set(hBatch, "128");
        set(hThreads, "0"); set(hLR, "0.003"); set(hLRMin, "0.0001"); set(hWD, "0.0001");
        g_preset = "High";
    } else {
        g_preset = "Custom";
    }
    g_lastInfo.clear();
    refresh();
}

void detectPreset() {
    if (iGames == 2000 && iPlys == 100 && iEpochs == 14 && iBatch == 64) g_preset = "Low";
    else if (iGames == 6000 && iPlys == 120 && iEpochs == 24 && iBatch == 64) g_preset = "Mid";
    else if (iGames == 10000 && iPlys == 150 && iEpochs == 30 && iBatch == 128) g_preset = "High";
    else g_preset = "Custom";
}

void onStart() {
    if (g_pi.hProcess) return;
    iGames = readInt(hGames, 2000);
    iPlys = readInt(hPlies, 100);
    iEpochs = readInt(hEpochs, 14);
    iBatch = readInt(hBatch, 64);
    iThreads = readInt(hThreads, 0);
    fLR = readFloat(hLR, 0.003f);
    fLRMin = readFloat(hLRMin, 0.0001f);
    fWD = readFloat(hWD, 0.0001f);

    if (iEpochs < 1 || iGames < 10 || iPlys < 4 || iBatch < 1) {
        setStatus("Invalid config: games>=10, plies>=4, epochs>=1, batch>=1.");
        return;
    }
    detectPreset();

    g_cfgText = "Preset: " + g_preset + "\nConfig: games=" + std::to_string(iGames) +
                "  plies=" + std::to_string(iPlys) +
                "  epochs=" + std::to_string(iEpochs) +
                "  batch=" + std::to_string(iBatch) +
                "  threads=" + (iThreads > 0 ? std::to_string(iThreads) : "auto") +
                "  lr=" + std::to_string(fLR) +
                "  lr_min=" + std::to_string(fLRMin) +
                "  wd=" + std::to_string(fWD) +
                "\nModel: AetherNet 768-128-64-1 (Adam + cosine LR + L2 + best checkpoint)";
    g_lastMetrics.clear();
    g_lastLog.clear();
    g_lastInfo.clear();
    std::remove("training_log.csv");

    std::string cmd = "cmd /c train_nn.exe --games " + std::to_string(iGames) +
                      " --plies " + std::to_string(iPlys) +
                      " --epochs " + std::to_string(iEpochs) +
                      " --batch " + std::to_string(iBatch);
    if (iThreads > 0) cmd += " --threads " + std::to_string(iThreads);
    cmd += " --lr " + std::to_string(fLR) +
           " --lr-min " + std::to_string(fLRMin) +
           " --wd " + std::to_string(fWD) +
           " > train_run.log 2>&1";

    if (!spawnChild(cmd)) {
        setStatus("Failed to start train_nn.exe.");
        return;
    }
    g_phase = 1;
    g_afterTraining = true;
    g_startTick = GetTickCount64();
    g_running = true;
    setRunningUI(true);
    setStatus("Training started (" + g_preset + ")...");
}

void onStop() {
    if (g_pi.hProcess) {
        TerminateProcess(g_pi.hProcess, 1);
        WaitForSingleObject(g_pi.hProcess, 5000);
        CloseHandle(g_pi.hProcess);
        g_pi.hProcess = nullptr;
    }
    g_phase = 0;
    g_running = false;
    setRunningUI(false);
    setStatus("Stopped.");
}

void onSelfPlay() {
    if (g_pi.hProcess) return;
    if (!spawnChild("cmd /c selfplay.exe 20 120 80 >> train_run.log 2>&1")) {
        setStatus("Failed to start selfplay.exe.");
        return;
    }
    g_phase = 2;
    g_afterTraining = false;
    g_startTick = GetTickCount64();
    setRunningUI(true);
    setStatus("Collecting self-play data...");
}

void createControls() {
    HINSTANCE hInst = reinterpret_cast<HINSTANCE>(GetWindowLongPtrA(g_hwnd, GWLP_HINSTANCE));

    g_fontUI = CreateFontA(16, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                          OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY,
                          DEFAULT_PITCH | FF_DONTCARE, "Segoe UI");
    g_fontSmall = CreateFontA(14, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                             OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY,
                             DEFAULT_PITCH | FF_DONTCARE, "Segoe UI");
    g_fontMono = CreateFontA(15, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                            OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY,
                            DEFAULT_PITCH | FF_DONTCARE, "Consolas");

    auto mkStatic = [&](const char* text, int x, int y, int w, int h, bool bold) {
        HWND ctrl = CreateWindowExA(0, "STATIC", text, SS_LEFT | (bold ? SS_CENTERIMAGE : 0),
                                   x, y, w, h, g_hwnd, nullptr, hInst, nullptr);
        if (ctrl && g_fontUI) SendMessageA(ctrl, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUI), TRUE);
        return ctrl;
    };

    auto mkEdit = [&](const char* text, int x, int y, int w, int h, bool readOnly,
                      bool multiline) {
        DWORD style = ES_AUTOHSCROLL | (readOnly ? ES_READONLY : 0);
        if (multiline) style |= ES_MULTILINE | ES_AUTOVSCROLL | WS_VSCROLL | WS_TABSTOP;
        HWND ctrl = CreateWindowExA(0, "EDIT", text, style | WS_CHILD | WS_VISIBLE,
                                   x, y, w, h, g_hwnd, nullptr, hInst, nullptr);
        if (ctrl) {
            if (g_fontMono) SendMessageA(ctrl, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontMono), TRUE);
            if (readOnly) SendMessageA(ctrl, EM_SETREADONLY, TRUE, 0);
        }
        return ctrl;
    };

    auto mkButton = [&](const char* text, int x, int y, int w, int h, int id, HFONT font) {
        HWND ctrl = CreateWindowExA(0, "BUTTON", text, BS_PUSHBUTTON | WS_CHILD | WS_VISIBLE,
                                   x, y, w, h, g_hwnd,
                                   reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), hInst, nullptr);
        if (ctrl && font) SendMessageA(ctrl, WM_SETFONT, reinterpret_cast<WPARAM>(font), TRUE);
        return ctrl;
    };

    auto mkCheck = [&](const char* text, int x, int y, int w, int h, int id) {
        HWND ctrl = CreateWindowExA(0, "BUTTON", text, BS_AUTOCHECKBOX | WS_CHILD | WS_VISIBLE,
                                   x, y, w, h, g_hwnd,
                                   reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), hInst, nullptr);
        if (ctrl && g_fontSmall) SendMessageA(ctrl, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontSmall), TRUE);
        return ctrl;
    };

    mkStatic("Aether 1.0 Flash - live training", 12, 8, 300, 24, true);
    mkStatic("AetherNet 768-128-64-1 | Adam + cosine + L2", 12, 32, 300, 20, false);

    mkStatic("Configuration", 12, 62, 300, 20, true);

    struct Field {
        const char* label;
        HWND* out;
        const char* value;
    };
    Field fields[] = {
        {"Games (self-play data):", &hGames, "2000"},
        {"Max plies per game:", &hPlies, "100"},
        {"Epochs:", &hEpochs, "14"},
        {"Batch size:", &hBatch, "64"},
        {"Threads (0=auto):", &hThreads, "0"},
        {"Learning rate:", &hLR, "0.003"},
        {"Min learning rate:", &hLRMin, "0.0001"},
        {"Weight decay (wd):", &hWD, "0.0001"},
    };
    int y = 86;
    for (const auto& f : fields) {
        mkStatic(f.label, 12, y + 3, 130, 20, false);
        HWND ed = CreateWindowExA(0, "EDIT", f.value, ES_AUTOHSCROLL | WS_CHILD | WS_VISIBLE,
                                 146, y, 170, 24, g_hwnd, nullptr, hInst, nullptr);
        if (ed) {
            if (g_fontMono) SendMessageA(ed, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontMono), TRUE);
            *f.out = ed;
        }
        y += 27;
    }

    mkStatic("Presets:", 12, 316, 300, 18, false);
    hBtnLow = mkButton("Low", 12, 338, 68, 26, IDC_LOW, g_fontSmall);
    hBtnMid = mkButton("Mid", 88, 338, 68, 26, IDC_MID, g_fontSmall);
    hBtnHigh = mkButton("High", 164, 338, 68, 26, IDC_HIGH, g_fontSmall);
    hBtnCustom = mkButton("Custom", 240, 338, 68, 26, IDC_CUSTOM, g_fontSmall);

    hChkSelf = mkCheck("Self-play after training", 12, 378, 300, 20, IDC_CHK_SELF);
    SendMessageA(hChkSelf, BM_SETCHECK, BST_CHECKED, 0);
    hChkPlot = mkCheck("Regenerate HTML + plots", 12, 402, 300, 20, IDC_CHK_PLOT);
    SendMessageA(hChkPlot, BM_SETCHECK, BST_CHECKED, 0);

    hBtnStart = mkButton("Start training", 12, 434, 140, 34, IDC_START, g_fontUI);
    hBtnStop = mkButton("Stop", 160, 434, 150, 34, IDC_STOP, g_fontUI);
    EnableWindow(hBtnStop, FALSE);
    hBtnSelf = mkButton("Collect self-play data", 12, 478, 300, 32, IDC_SELF, g_fontUI);

    hStatus = mkEdit("", 12, 522, 300, 150, true, true);

    mkStatic("Live metrics (training_log.csv)", 330, 8, 580, 20, true);
    hMetrics = mkEdit("", 330, 30, 580, 230, true, true);
    mkStatic("Log (train_run.log)", 330, 272, 580, 20, true);
    hLog = mkEdit("", 330, 296, 580, 356, true, true);
    mkStatic("Info", 330, 660, 580, 20, true);
    hInfo = mkEdit("", 330, 684, 580, 160, true, true);

    SetTimer(g_hwnd, 1, 500, nullptr);
}

} // namespace

int APIENTRY WinMain(HINSTANCE hInst, HINSTANCE, LPSTR, int nCmdShow) {
    (void)hInst;
    (void)nCmdShow;

    WNDCLASSA wc{};
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = [](HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) -> LRESULT {
        switch (msg) {
        case WM_CREATE:
            g_hwnd = hwnd;
            createControls();
            return 0;
        case WM_TIMER:
            if (wParam == 1) refresh();
            return 0;
        case WM_COMMAND:
            switch (LOWORD(wParam)) {
            case IDC_START: onStart(); return 0;
            case IDC_STOP: onStop(); return 0;
            case IDC_SELF: onSelfPlay(); return 0;
            case IDC_LOW: applyPreset(0); return 0;
            case IDC_MID: applyPreset(1); return 0;
            case IDC_HIGH: applyPreset(2); return 0;
            case IDC_CUSTOM: applyPreset(3); return 0;
            }
            return 0;
        case WM_DESTROY:
            if (g_pi.hProcess) {
                TerminateProcess(g_pi.hProcess, 1);
                WaitForSingleObject(g_pi.hProcess, 5000);
                CloseHandle(g_pi.hProcess);
                g_pi.hProcess = nullptr;
            }
            if (g_fontUI) DeleteObject(g_fontUI);
            if (g_fontSmall) DeleteObject(g_fontSmall);
            if (g_fontMono) DeleteObject(g_fontMono);
            PostQuitMessage(0);
            return 0;
        }
        return DefWindowProcA(hwnd, msg, wParam, lParam);
    };

    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
    wc.lpszClassName = "AetherTrainGuiClass";
    if (!RegisterClassA(&wc)) return 1;

    RECT rc{0, 0, CLIENT_W, CLIENT_H};
    AdjustWindowRect(&rc, WS_OVERLAPPEDWINDOW, FALSE);

    HWND hwnd = CreateWindowExA(0, wc.lpszClassName, "Aether 1.0 Flash - Training",
                               WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
                               rc.right - rc.left, rc.bottom - rc.top,
                               nullptr, nullptr, hInst, nullptr);
    if (!hwnd) return 1;

    g_hwnd = hwnd;
    ShowWindow(hwnd, nCmdShow);
    UpdateWindow(hwnd);

    bool autoMode = false;
    bool nopost = false;
    int ag = 2000, ap = 100, ae = 14, at = 0;
    {
        std::string cl = GetCommandLineA();
        size_t apos = cl.find("--auto");
        if (apos != std::string::npos) {
            autoMode = true;
            char* p = &cl[0] + apos + 6;
            ag = static_cast<int>(std::strtol(p, &p, 10));
            ap = static_cast<int>(std::strtol(p, &p, 10));
            ae = static_cast<int>(std::strtol(p, &p, 10));
            at = static_cast<int>(std::strtol(p, &p, 10));
            if (ag <= 0) ag = 2000;
            if (ap <= 0) ap = 100;
            if (ae <= 0) ae = 14;
            nopost = cl.find("--nopost") != std::string::npos;
            {
                FILE* f = std::fopen("gui_test.log", "w");
                if (f) {
                    std::fprintf(f, "AUTO_CONFIG games=%d plies=%d epochs=%d threads=%d nopost=%d\n",
                                 ag, ap, ae, at, nopost ? 1 : 0);
                    std::fclose(f);
                }
            }
        }
    }
    if (autoMode) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%d", ag); SetWindowTextA(hGames, buf);
        std::snprintf(buf, sizeof(buf), "%d", ap); SetWindowTextA(hPlies, buf);
        std::snprintf(buf, sizeof(buf), "%d", ae); SetWindowTextA(hEpochs, buf);
        std::snprintf(buf, sizeof(buf), "%d", at); SetWindowTextA(hThreads, buf);
        if (nopost) {
            SendMessageA(hChkSelf, BM_SETCHECK, BST_UNCHECKED, 0);
            SendMessageA(hChkPlot, BM_SETCHECK, BST_UNCHECKED, 0);
        }
        // Simulate clicking a preset button to exercise the button handler.
        int presetId = IDC_CUSTOM;
        if (ag == 2000 && ap == 100 && ae == 14) presetId = IDC_LOW;
        else if (ag == 6000 && ap == 120 && ae == 24) presetId = IDC_MID;
        else if (ag == 20000 && ap == 150 && ae == 40) presetId = IDC_HIGH;
        HWND presetBtn = nullptr;
        if (presetId == IDC_LOW) presetBtn = hBtnLow;
        else if (presetId == IDC_MID) presetBtn = hBtnMid;
        else if (presetId == IDC_HIGH) presetBtn = hBtnHigh;
        if (presetBtn) SendMessageA(presetBtn, BM_CLICK, 0, 0);
        onStart();
        g_autoMode = true;
        if (nopost) g_afterTraining = false;
    }

    MSG msg;
    ULONGLONG autoTick = GetTickCount64();
    while (GetMessageA(&msg, nullptr, 0, 0) > 0) {
        if (g_autoMode) {
            if (!g_pi.hProcess && g_lastExit >= 0) {
                FILE* f = std::fopen("gui_test.log", "a");
                if (f) {
                    std::fprintf(f, "AUTO_DONE exit=%d phase=%d\n", g_lastExit, g_phase);
                    std::fclose(f);
                }
                PostQuitMessage(0);
                break;
            }
            if (GetTickCount64() - autoTick > 600000) {
                FILE* f = std::fopen("gui_test.log", "a");
                if (f) {
                    std::fprintf(f, "AUTO_TIMEOUT running=%d exit=%d phase=%d\n",
                                 g_pi.hProcess ? 1 : 0, g_lastExit, g_phase);
                    std::fclose(f);
                }
                PostQuitMessage(0);
                break;
            }
        }
        TranslateMessage(&msg);
        DispatchMessageA(&msg);
    }
    return 0;
}