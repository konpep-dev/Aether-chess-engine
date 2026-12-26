// Aether 1.0 Flash — playable Win32 GUI (GDI, no external dependencies)
// Build: g++ -O3 -std=c++17 -Wall -Wextra -mwindows -DUNICODE -D_UNICODE -static
//        -static-libgcc -static-libstdc++ -o aether_gui.exe aether_gui.cpp -lgdi32 -luser32
#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <windows.h>

#include "aether_core.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cwchar>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace aether;

namespace {

constexpr int CLIENT_W = 1080;
constexpr int CLIENT_H = 728;
constexpr int BOARD_X = 24;
constexpr int BOARD_Y = 56;
constexpr int SQ = 80;
constexpr int BOARD_PX = SQ * 8;
constexpr int PANEL_X = 692;
constexpr int PANEL_W = 364;
constexpr UINT WM_APP_ENGINE_MOVE = WM_APP + 1;

const COLORREF COL_BG = RGB(15, 17, 21);
const COLORREF COL_PANEL = RGB(22, 26, 34);
const COLORREF COL_PANEL2 = RGB(29, 35, 46);
const COLORREF COL_BUTTON = RGB(32, 39, 52);
const COLORREF COL_BUTTON_BORDER = RGB(58, 70, 90);
const COLORREF COL_BORDER = RGB(42, 49, 64);
const COLORREF COL_TEXT = RGB(230, 237, 243);
const COLORREF COL_MUTED = RGB(139, 148, 158);
const COLORREF COL_GREEN = RGB(126, 231, 135);
const COLORREF COL_BLUE = RGB(88, 166, 255);
const COLORREF COL_RED = RGB(255, 123, 114);
const COLORREF COL_YELLOW = RGB(227, 179, 65);
const COLORREF COL_PURPLE = RGB(210, 168, 255);
const COLORREF COL_LIGHT_SQ = RGB(240, 217, 181);
const COLORREF COL_DARK_SQ = RGB(181, 136, 99);
const COLORREF COL_LIGHT_COORD = RGB(150, 105, 70);
const COLORREF COL_DARK_COORD = RGB(240, 217, 181);

const wchar_t* kPieceGlyph[2][7] = {
    { L"", L"P", L"N", L"B", L"R", L"Q", L"K" },
    { L"", L"p", L"n", L"b", L"r", L"q", L"k" }
};

enum ButtonId { BTN_NEW = 1, BTN_UNDO, BTN_SIDE, BTN_TIME };

struct UIButton {
    RECT rc{};
    int id = 0;
};

struct LiveInfo {
    int depth = 0;
    int whiteCp = 0;
    int mate = 0;
    uint64_t nodes = 0;
    long long timeMs = 0;
    long long nps = 0;
    std::string pv;
};

struct EngineResult {
    uint64_t gen = 0;
    Move move{};
    bool ok = false;
};

struct PromoState {
    bool active = false;
    int from = -1;
    int to = -1;
    std::vector<Move> moves;
};

struct EvalView {
    bool have = false;
    int depth = 0;
    int whiteCp = 0;
    int mate = 0;
    uint64_t nodes = 0;
    long long timeMs = 0;
    long long nps = 0;
    std::wstring pv;
};

struct AppState {
    std::unique_ptr<SearchContext> ctx;
    std::thread searchThread;
    std::mutex liveMutex;
    LiveInfo live;
    EngineResult engineResult;
    bool searching = false;
    uint64_t gen = 0;
    std::chrono::steady_clock::time_point searchStart{};

    Position pos;
    std::vector<Position> positions;
    std::vector<Move> moves;
    std::vector<std::string> san;
    int humanColor = WHITE;
    bool flip = false;
    long long thinkMs = 1500;
    int selected = -1;
    std::vector<int> legalTargets;
    Move lastMove{};
    bool gameOver = false;
    std::string result;
    PromoState promo;
    UIButton buttons[4];

    HFONT fTitle = nullptr;
    HFONT fSub = nullptr;
    HFONT fStatus = nullptr;
    HFONT fCard = nullptr;
    HFONT fLabel = nullptr;
    HFONT fValue = nullptr;
    HFONT fSmall = nullptr;
    HFONT fMoves = nullptr;
    HFONT fPiece = nullptr;
    HFONT fCoord = nullptr;
    HFONT fBtn = nullptr;
    HFONT fEval = nullptr;
};

AppState g;
HWND g_hwnd = nullptr;

inline RECT makeRect(int l, int t, int r, int b) {
    RECT rc{ l, t, r, b };
    return rc;
}

inline COLORREF blend(COLORREF a, COLORREF b, double t) {
    t = std::clamp(t, 0.0, 1.0);
    int r = static_cast<int>(GetRValue(a) + (GetRValue(b) - GetRValue(a)) * t + 0.5);
    int gg = static_cast<int>(GetGValue(a) + (GetGValue(b) - GetGValue(a)) * t + 0.5);
    int bl = static_cast<int>(GetBValue(a) + (GetBValue(b) - GetBValue(a)) * t + 0.5);
    return RGB(r, gg, bl);
}

inline std::wstring widen(const std::string& s) {
    return std::wstring(s.begin(), s.end());
}

inline bool isLightSq(int sq) {
    return ((sq & 7) + (sq >> 3)) & 1;
}

inline std::string sqName(int sq) {
    std::string s;
    s += static_cast<char>('a' + (sq & 7));
    s += static_cast<char>('1' + (sq >> 3));
    return s;
}

inline char promoChar(int t) {
    switch (t) {
        case KNIGHT: return 'n';
        case BISHOP: return 'b';
        case ROOK: return 'r';
        default: return 'q';
    }
}

std::string formatUInt(uint64_t n) {
    std::string s = std::to_string(n);
    std::string out;
    int count = 0;
    for (auto it = s.rbegin(); it != s.rend(); ++it) {
        if (count && count % 3 == 0) out += ',';
        out += *it;
        ++count;
    }
    std::reverse(out.begin(), out.end());
    return out;
}

std::wstring formatSpeed(long long nps) {
    wchar_t buf[64];
    if (nps >= 1000000) {
        std::swprintf(buf, 64, L"%.2f Mnps", nps / 1000000.0);
    } else if (nps >= 1000) {
        std::swprintf(buf, 64, L"%.1f knps", nps / 1000.0);
    } else {
        std::swprintf(buf, 64, L"%lld nps", nps);
    }
    return buf;
}

std::wstring formatSeconds(long long ms) {
    wchar_t buf[64];
    std::swprintf(buf, 64, L"%.2f s", ms / 1000.0);
    return buf;
}

std::wstring formatThinkTime(long long ms) {
    if (ms % 1000 == 0) return std::to_wstring(ms / 1000) + L" s";
    wchar_t buf[32];
    std::swprintf(buf, 32, L"%.1f s", ms / 1000.0);
    return buf;
}

std::wstring formatEvalWhite(const EvalView& ev) {
    if (!ev.have) return L"\u2014";
    if (ev.mate > 0) return L"#" + std::to_wstring(ev.mate);
    if (ev.mate < 0) return L"#-" + std::to_wstring(-ev.mate);
    wchar_t buf[48];
    std::swprintf(buf, 48, L"%+.2f", ev.whiteCp / 100.0);
    return buf;
}

RECT squareRect(int sq) {
    int f = sq & 7;
    int r = sq >> 3;
    int col = g.flip ? (7 - f) : f;
    int row = g.flip ? r : (7 - r);
    return makeRect(BOARD_X + col * SQ, BOARD_Y + row * SQ,
                    BOARD_X + (col + 1) * SQ, BOARD_Y + (row + 1) * SQ);
}

int pixelToSquare(int x, int y) {
    if (x < BOARD_X || x >= BOARD_X + BOARD_PX ||
        y < BOARD_Y || y >= BOARD_Y + BOARD_PX) return -1;
    int col = (x - BOARD_X) / SQ;
    int row = (y - BOARD_Y) / SQ;
    int f = g.flip ? (7 - col) : col;
    int r = g.flip ? row : (7 - row);
    return r * 8 + f;
}

RECT promoOptionRect(int i) {
    constexpr int optW = 78;
    constexpr int optH = 78;
    constexpr int gap = 8;
    constexpr int total = 4 * optW + 3 * gap;
    int left = BOARD_X + (BOARD_PX - total) / 2;
    int top = BOARD_Y + (BOARD_PX - optH) / 2;
    return makeRect(left + i * (optW + gap), top,
                    left + i * (optW + gap) + optW, top + optH);
}

std::string moveToSAN(const Position& before, const Move& m, const Position& after) {
    int pc = before.board[m.from];
    int type = pieceType(pc);
    int color = pieceColor(pc);
    bool capture = ((m.flags & FLAG_EP) != 0) || (before.board[m.to] != 0);

    std::string s;
    if (m.flags & FLAG_KCASTLE) s = "O-O";
    else if (m.flags & FLAG_QCASTLE) s = "O-O-O";
    else if (type == PAWN) {
        if (capture) {
            s += static_cast<char>('a' + (m.from & 7));
            s += 'x';
        }
        s += sqName(m.to);
        if (m.promo != 0) {
            s += '=';
            s += promoChar(m.promo);
        }
    } else {
        static const char kLetters[7] = { 0, 'P', 'N', 'B', 'R', 'Q', 'K' };
        s += kLetters[type];

        std::vector<Move> legal;
        generateLegalMoves(before, legal);
        bool needFile = false;
        bool needRank = false;
        for (const Move& o : legal) {
            if (o.from == m.from || o.to != m.to) continue;
            int opc = before.board[o.from];
            if (pieceType(opc) != type || pieceColor(opc) != color) continue;
            if (o.promo != m.promo) continue;
            if ((o.from >> 3) == (m.from >> 3)) needFile = true;
            if ((o.from & 7) == (m.from & 7)) needRank = true;
        }
        if (needFile || needRank) {
            if (needFile) s += static_cast<char>('a' + (m.from & 7));
            if (needRank) s += static_cast<char>('1' + (m.from >> 3));
        }
        if (capture) s += 'x';
        s += sqName(m.to);
    }

    if (isCheckmate(after)) s += '#';
    else if (inCheck(after)) s += '+';
    return s;
}

bool insufficientMaterial(const Position& p) {
    int count = 0;
    bool minorOnly = true;
    for (int sq = 0; sq < 64; ++sq) {
        int pc = p.board[sq];
        if (pc == 0 || pieceType(pc) == KING) continue;
        ++count;
        if (pieceType(pc) != KNIGHT && pieceType(pc) != BISHOP) minorOnly = false;
    }
    return count == 0 || (count == 1 && minorOnly);
}

bool hasThreefold(const std::vector<Position>& positions) {
    uint64_t h = positions.back().hash;
    int count = 0;
    for (const Position& pp : positions) {
        if (pp.hash == h) ++count;
    }
    return count >= 3;
}

void checkGameOver() {
    if (g.gameOver) return;
    std::vector<Move> legal;
    generateLegalMoves(g.pos, legal);
    if (legal.empty()) {
        g.gameOver = true;
        if (inCheck(g.pos)) {
            g.result = (g.pos.side != g.humanColor) ? "Checkmate \u2014 you win" : "Checkmate \u2014 Aether wins";
        } else {
            g.result = "Stalemate \u2014 draw";
        }
        return;
    }
    if (g.pos.halfmove >= 100) {
        g.gameOver = true;
        g.result = "Draw \u2014 50-move rule";
        return;
    }
    if (hasThreefold(g.positions)) {
        g.gameOver = true;
        g.result = "Draw \u2014 threefold repetition";
        return;
    }
    if (insufficientMaterial(g.pos)) {
        g.gameOver = true;
        g.result = "Draw \u2014 insufficient material";
    }
}

void clearLive() {
    std::lock_guard<std::mutex> lock(g.liveMutex);
    g.live = LiveInfo{};
    g.engineResult = EngineResult{};
}

void publishLive(const Position& root, const SearchContext& ctx, int depth,
                 int score, const std::string& pv) {
    LiveInfo info;
    info.depth = depth;
    info.pv = pv;
    info.nodes = ctx.nodes;
    auto now = std::chrono::steady_clock::now();
    long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - ctx.start).count();
    info.timeMs = ms;
    info.nps = (ms > 0)
        ? static_cast<long long>((ctx.nodes * 1000ULL) / static_cast<uint64_t>(ms))
        : 0;

    if (score > MATE_IN_MAX) {
        int plies = MATE - score;
        int m = (plies + 1) / 2;
        info.mate = (root.side == WHITE) ? m : -m;
        info.whiteCp = 0;
    } else if (score < -MATE_IN_MAX) {
        int plies = MATE + score;
        int m = -(plies + 1) / 2;
        info.mate = (root.side == WHITE) ? m : -m;
        info.whiteCp = 0;
    } else {
        info.whiteCp = (root.side == WHITE) ? score : -score;
        info.mate = 0;
    }

    std::lock_guard<std::mutex> lock(g.liveMutex);
    g.live = info;
}

void runEngineSearch(Position root, int maxDepth, long long timeLimitMs, uint64_t gen) {
    SearchContext& ctx = *g.ctx.get();
    ctx.path.clear();
    ctx.path.push_back(root.hash);

    std::vector<Move> legal;
    generateLegalMoves(root, legal);
    if (legal.empty()) {
        std::lock_guard<std::mutex> lock(g.liveMutex);
        g.engineResult = EngineResult{ gen, Move{}, false };
        PostMessageW(g_hwnd, WM_APP_ENGINE_MOVE, static_cast<WPARAM>(gen), 0);
        return;
    }

    Move bestOverall = legal[0];
    for (int depth = 1; depth <= maxDepth; ++depth) {
        if (timeLimitMs > 0 && ctx.timeUp()) break;
        Move iterBest{};
        int score = searchRoot(root, depth, ctx, iterBest);
        if (ctx.stopped()) break;
        if (moveValid(iterBest)) bestOverall = iterBest;

        std::vector<Move> pv = extractPV(root, ctx, 10);
        std::string pvStr = pvToUCI(pv);
        if (pvStr.empty()) pvStr = moveToUCI(bestOverall);
        publishLive(root, ctx, depth, score, pvStr);
    }

    {
        std::lock_guard<std::mutex> lock(g.liveMutex);
        g.engineResult = EngineResult{ gen, bestOverall, true };
    }
    PostMessageW(g_hwnd, WM_APP_ENGINE_MOVE, static_cast<WPARAM>(gen), 0);
}

void cancelSearch() {
    ++g.gen;
    if (g.searchThread.joinable()) {
        g.ctx->stop.store(true, std::memory_order_relaxed);
        g.searchThread.join();
    }
    g.searching = false;
}

void startEngineSearch() {
    if (g.gameOver || g.pos.side == g.humanColor) return;
    cancelSearch();
    uint64_t myGen = g.gen;

    g.ctx->resetSearch();
    g.ctx->timeLimitMs = g.thinkMs;
    g.ctx->start = std::chrono::steady_clock::now();
    g.searchStart = g.ctx->start;
    clearLive();
    g.searching = true;

    Position root = g.pos;
    long long limit = g.thinkMs;
    g.searchThread = std::thread([root, limit, myGen]() {
        runEngineSearch(root, 64, limit, myGen);
    });
}

bool findLegalMove(const Position& p, const Move& target, Move& out) {
    std::vector<Move> legal;
    generateLegalMoves(p, legal);
    for (const Move& m : legal) {
        if (m.from == target.from && m.to == target.to && m.promo == target.promo) {
            out = m;
            return true;
        }
    }
    return false;
}

void clearSelection() {
    g.selected = -1;
    g.legalTargets.clear();
}

void commitMove(const Move& m, bool fromEngine) {
    Position before = g.pos;
    Position after = makeMove(before, m);
    std::string san = moveToSAN(before, m, after);
    g.positions.push_back(after);
    g.moves.push_back(m);
    g.san.push_back(san);
    g.pos = after;
    g.lastMove = m;
    clearSelection();
    g.promo.active = false;
    if (!fromEngine) clearLive();
    checkGameOver();
}

void selectSquare(int sq) {
    g.selected = sq;
    g.legalTargets.clear();
    std::vector<Move> legal;
    generateLegalMoves(g.pos, legal);
    for (const Move& m : legal) {
        if (m.from == sq) {
            g.legalTargets.push_back(m.to);
        }
    }
    std::sort(g.legalTargets.begin(), g.legalTargets.end());
    g.legalTargets.erase(std::unique(g.legalTargets.begin(), g.legalTargets.end()),
                         g.legalTargets.end());
}

void finishPromotion(int pieceTypeChosen) {
    if (!g.promo.active) return;
    Move chosen{};
    bool found = false;
    for (const Move& m : g.promo.moves) {
        if (m.promo == pieceTypeChosen) {
            chosen = m;
            found = true;
            break;
        }
    }
    g.promo.active = false;
    g.promo.moves.clear();
    if (found) {
        commitMove(chosen, false);
        if (!g.gameOver) startEngineSearch();
    }
    if (g_hwnd) InvalidateRect(g_hwnd, nullptr, FALSE);
}

void handlePromoClick(int x, int y) {
    static const int kOpts[4] = { QUEEN, ROOK, BISHOP, KNIGHT };
    if (y >= BOARD_Y && y < BOARD_Y + BOARD_PX &&
        x >= BOARD_X && x < BOARD_X + BOARD_PX) {
        for (int i = 0; i < 4; ++i) {
            RECT r = promoOptionRect(i);
            if (PtInRect(&r, POINT{ x, y })) {
                finishPromotion(kOpts[i]);
                return;
            }
        }
    }
    g.promo.active = false;
    g.promo.moves.clear();
    InvalidateRect(g_hwnd, nullptr, FALSE);
}

void handleBoardClick(int x, int y) {
    if (g.promo.active) {
        handlePromoClick(x, y);
        return;
    }
    // Safety: if searching flag is stuck but no thread is running, clear it
    if (g.searching && !g.searchThread.joinable()) {
        g.searching = false;
    }
    if (g.gameOver || g.searching || g.pos.side != g.humanColor) return;
    int sq = pixelToSquare(x, y);
    if (sq < 0) {
        clearSelection();
        InvalidateRect(g_hwnd, nullptr, FALSE);
        return;
    }

    int pc = g.pos.board[sq];
    if (g.selected >= 0 && !(pc != 0 && pieceColor(pc) == g.humanColor)) {
        Move chosen{};
        bool found = false;
        std::vector<Move> cand;
        std::vector<Move> legal;
        generateLegalMoves(g.pos, legal);
        for (const Move& m : legal) {
            if (m.from == g.selected && m.to == sq) {
                cand.push_back(m);
                if (!found && m.promo == 0) {
                    chosen = m;
                    found = true;
                }
            }
        }
        if (!cand.empty()) {
            if (cand.size() > 1 || cand[0].promo != 0) {
                g.promo.active = true;
                g.promo.from = g.selected;
                g.promo.to = sq;
                g.promo.moves = cand;
            } else {
                commitMove(cand[0], false);
                if (!g.gameOver) startEngineSearch();
            }
            InvalidateRect(g_hwnd, nullptr, FALSE);
            return;
        }
        clearSelection();
    } else if (pc != 0 && pieceColor(pc) == g.humanColor) {
        selectSquare(sq);
    } else {
        clearSelection();
    }
    InvalidateRect(g_hwnd, nullptr, FALSE);
}

void onEngineMove(uint64_t gen) {
    if (gen != g.gen || !g.searching) return;
    if (g.searchThread.joinable()) g.searchThread.join();
    g.searching = false;

    EngineResult res;
    {
        std::lock_guard<std::mutex> lock(g.liveMutex);
        res = g.engineResult;
    }
    if (!g.gameOver) {
        if (res.ok) {
            Move legal{};
            if (findLegalMove(g.pos, res.move, legal)) {
                commitMove(legal, true);
            } else {
                // Fallback: pick first legal move if engine's move isn't legal
                std::vector<Move> legalMoves;
                generateLegalMoves(g.pos, legalMoves);
                if (!legalMoves.empty()) {
                    commitMove(legalMoves[0], true);
                }
            }
            if (!g.gameOver && g.pos.side != g.humanColor) startEngineSearch();
        } else {
            // Engine produced no move; if it's still engine's turn, retry
            if (g.pos.side != g.humanColor) startEngineSearch();
        }
    }
    if (g_hwnd) InvalidateRect(g_hwnd, nullptr, FALSE);
}

void newGame() {
    cancelSearch();
    g.positions.clear();
    g.moves.clear();
    g.san.clear();
    g.pos = startPosition();
    g.positions.push_back(g.pos);
    clearSelection();
    g.promo.active = false;
    g.promo.moves.clear();
    g.lastMove = Move{};
    g.gameOver = false;
    g.result.clear();
    clearLive();
    std::fill(g.ctx->tt.begin(), g.ctx->tt.end(), TTEntry{});
    g.ctx->resetSearch();
    if (g.humanColor == BLACK) startEngineSearch();
    if (g_hwnd) InvalidateRect(g_hwnd, nullptr, FALSE);
}

void undoMove() {
    if (g.moves.empty()) return;
    cancelSearch();
    g.promo.active = false;
    g.promo.moves.clear();
    do {
        g.positions.pop_back();
        g.moves.pop_back();
        g.san.pop_back();
    } while (!g.moves.empty() && g.positions.back().side != g.humanColor);
    g.pos = g.positions.back();
    g.lastMove = g.moves.empty() ? Move{} : g.moves.back();
    clearSelection();
    g.gameOver = false;
    g.result.clear();
    clearLive();
    g.ctx->resetSearch();
    checkGameOver();
    if (!g.gameOver && g.pos.side != g.humanColor) startEngineSearch();
    if (g_hwnd) InvalidateRect(g_hwnd, nullptr, FALSE);
}

void cycleThinkTime() {
    static const long long kTimes[] = { 500, 1500, 3000, 5000, 10000 };
    for (size_t i = 0; i < 5; ++i) {
        if (g.thinkMs == kTimes[i]) {
            g.thinkMs = kTimes[(i + 1) % 5];
            if (g_hwnd) InvalidateRect(g_hwnd, nullptr, FALSE);
            return;
        }
    }
    g.thinkMs = 500;
    if (g_hwnd) InvalidateRect(g_hwnd, nullptr, FALSE);
}

void handleButton(int id) {
    switch (id) {
        case BTN_NEW:
            newGame();
            break;
        case BTN_UNDO:
            undoMove();
            break;
        case BTN_SIDE:
            g.humanColor ^= 1;
            g.flip = (g.humanColor == BLACK);
            newGame();
            break;
        case BTN_TIME:
            cycleThinkTime();
            break;
        default:
            break;
    }
}

void fillRectColor(HDC dc, const RECT& rc, COLORREF color) {
    HBRUSH br = CreateSolidBrush(color);
    FillRect(dc, &rc, br);
    DeleteObject(br);
}

void paintPanel(HDC dc, const RECT& rc, COLORREF fill, COLORREF border, int radius = 12) {
    HBRUSH br = CreateSolidBrush(fill);
    HPEN pen = CreatePen(PS_SOLID, 1, border);
    HBRUSH oldBr = (HBRUSH)SelectObject(dc, br);
    HPEN oldPen = (HPEN)SelectObject(dc, pen);
    RoundRect(dc, rc.left, rc.top, rc.right, rc.bottom, radius, radius);
    SelectObject(dc, oldBr);
    SelectObject(dc, oldPen);
    DeleteObject(br);
    DeleteObject(pen);
}

void paintBorder(HDC dc, const RECT& rc, COLORREF border, int radius = 12) {
    HBRUSH nullBr = (HBRUSH)GetStockObject(NULL_BRUSH);
    HPEN pen = CreatePen(PS_SOLID, 1, border);
    HBRUSH oldBr = (HBRUSH)SelectObject(dc, nullBr);
    HPEN oldPen = (HPEN)SelectObject(dc, pen);
    RoundRect(dc, rc.left, rc.top, rc.right, rc.bottom, radius, radius);
    SelectObject(dc, oldBr);
    SelectObject(dc, oldPen);
    DeleteObject(pen);
}

void paintText(HDC dc, const std::wstring& text, const RECT& rc,
               HFONT font, COLORREF color, UINT flags) {
    if (font) SelectObject(dc, font);
    SetTextColor(dc, color);
    SetBkMode(dc, TRANSPARENT);
    RECT copy = rc;
    DrawTextW(dc, text.c_str(), static_cast<int>(text.size()), &copy, flags);
}

void paintPieceGlyph(HDC dc, const wchar_t* glyph, RECT r,
                     int color, HFONT font, bool onDark) {
    if (!glyph || !*glyph) return;
    const std::wstring s(glyph);
    if (font) SelectObject(dc, font);
    SetBkMode(dc, TRANSPARENT);
    if (color == WHITE) {
        RECT sh = r;
        OffsetRect(&sh, 2, 2);
        SetTextColor(dc, RGB(38, 28, 18));
        DrawTextW(dc, s.c_str(), static_cast<int>(s.size()), &sh,
                  DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        SetTextColor(dc, RGB(250, 250, 247));
        DrawTextW(dc, s.c_str(), static_cast<int>(s.size()), &r,
                  DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    } else if (onDark) {
        static const int dx[4] = { -1, 1, 0, 0 };
        static const int dy[4] = { 0, 0, -1, 1 };
        SetTextColor(dc, RGB(215, 222, 232));
        for (int i = 0; i < 4; ++i) {
            RECT sh = r;
            OffsetRect(&sh, dx[i], dy[i]);
            DrawTextW(dc, s.c_str(), static_cast<int>(s.size()), &sh,
                      DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        }
        SetTextColor(dc, RGB(14, 16, 20));
        DrawTextW(dc, s.c_str(), static_cast<int>(s.size()), &r,
                  DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    } else {
        SetTextColor(dc, RGB(14, 16, 20));
        DrawTextW(dc, s.c_str(), static_cast<int>(s.size()), &r,
                  DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    }
}

HFONT makeFont(int height, int weight, const wchar_t* face) {
    return CreateFontW(height, 0, 0, 0, weight, FALSE, FALSE, FALSE,
                       DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                       CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, face);
}

void createFonts() {
    g.fTitle = makeFont(-32, 700, L"Segoe UI");
    g.fSub = makeFont(-15, 400, L"Segoe UI");
    g.fStatus = makeFont(-22, 700, L"Segoe UI");
    g.fCard = makeFont(-14, 700, L"Segoe UI");
    g.fLabel = makeFont(-15, 400, L"Segoe UI");
    g.fValue = makeFont(-16, 600, L"Segoe UI");
    g.fSmall = makeFont(-13, 400, L"Segoe UI");
    g.fMoves = makeFont(-15, 400, L"Segoe UI");
    g.fPiece = makeFont(-60, 700, L"Segoe UI");
    g.fCoord = makeFont(-13, 700, L"Segoe UI");
    g.fBtn = makeFont(-15, 600, L"Segoe UI");
    g.fEval = makeFont(-15, 700, L"Segoe UI");
}

void destroyFonts() {
    HFONT fonts[] = { g.fTitle, g.fSub, g.fStatus, g.fCard, g.fLabel, g.fValue,
                      g.fSmall, g.fMoves, g.fPiece, g.fCoord, g.fBtn, g.fEval };
    for (HFONT f : fonts) {
        if (f) DeleteObject(f);
    }
}

void layoutButtons() {
    int w = (PANEL_W - 12) / 2;
    int h = 38;
    g.buttons[0] = { makeRect(PANEL_X, 612, PANEL_X + w, 612 + h), BTN_NEW };
    g.buttons[1] = { makeRect(PANEL_X + w + 12, 612, PANEL_X + PANEL_W, 612 + h), BTN_UNDO };
    g.buttons[2] = { makeRect(PANEL_X, 658, PANEL_X + w, 658 + h), BTN_SIDE };
    g.buttons[3] = { makeRect(PANEL_X + w + 12, 658, PANEL_X + PANEL_W, 658 + h), BTN_TIME };
}

EvalView getEvalView() {
    EvalView ev;
    LiveInfo info;
    {
        std::lock_guard<std::mutex> lock(g.liveMutex);
        info = g.live;
    }
    if (g.searching) {
        ev.have = true;
        ev.depth = info.depth;
        ev.whiteCp = info.whiteCp;
        ev.mate = info.mate;
        ev.pv = widen(info.pv);
        ev.nodes = g.ctx->liveNodes.load(std::memory_order_relaxed);
        auto now = std::chrono::steady_clock::now();
        long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - g.searchStart).count();
        ev.timeMs = ms;
        ev.nps = (ms > 0)
            ? static_cast<long long>((ev.nodes * 1000ULL) / static_cast<uint64_t>(ms))
            : 0;
    } else if (info.depth > 0) {
        ev.have = true;
        ev.depth = info.depth;
        ev.whiteCp = info.whiteCp;
        ev.mate = info.mate;
        ev.nodes = info.nodes;
        ev.timeMs = info.timeMs;
        ev.nps = info.nps;
        ev.pv = widen(info.pv);
    } else {
        int cp = evaluate(g.pos);
        ev.have = true;
        ev.depth = 0;
        ev.mate = 0;
        ev.whiteCp = (g.pos.side == WHITE) ? cp : -cp;
    }
    return ev;
}

void paintHeader(HDC dc) {
    paintText(dc, L"AETHER", makeRect(24, 6, 200, 48), g.fTitle, COL_TEXT,
              DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    paintText(dc, L"1.0 Flash  \u00b7  AetherNet neural engine  \u00b7  768\u2192128\u219264\u21921",
              makeRect(206, 16, 700, 46), g.fSub, COL_MUTED,
              DT_LEFT | DT_VCENTER | DT_SINGLELINE);
}

void paintLegalMarker(HDC dc, int sq) {
    RECT sr = squareRect(sq);
    bool capture = (g.pos.board[sq] != 0);
    COLORREF col = isLightSq(sq) ? RGB(25, 110, 75) : RGB(180, 245, 200);

    if (capture) {
        RECT ring{ sr.left + 4, sr.top + 4, sr.right - 4, sr.bottom - 4 };
        HPEN pen = CreatePen(PS_SOLID, 5, col);
        HBRUSH nullBr = (HBRUSH)GetStockObject(NULL_BRUSH);
        HPEN oldPen = (HPEN)SelectObject(dc, pen);
        HBRUSH oldBr = (HBRUSH)SelectObject(dc, nullBr);
        Ellipse(dc, ring.left, ring.top, ring.right, ring.bottom);
        SelectObject(dc, oldPen);
        SelectObject(dc, oldBr);
        DeleteObject(pen);
    } else {
        RECT dot{ sr.left + 27, sr.top + 27, sr.right - 27, sr.bottom - 27 };
        HBRUSH br = CreateSolidBrush(col);
        HPEN nullPen = (HPEN)GetStockObject(NULL_PEN);
        HPEN oldPen = (HPEN)SelectObject(dc, nullPen);
        HBRUSH oldBr = (HBRUSH)SelectObject(dc, br);
        Ellipse(dc, dot.left, dot.top, dot.right, dot.bottom);
        SelectObject(dc, oldPen);
        SelectObject(dc, oldBr);
        DeleteObject(br);
    }
}

void paintBoard(HDC dc) {
    fillRectColor(dc, makeRect(BOARD_X - 5, BOARD_Y - 5,
                               BOARD_X + BOARD_PX + 5, BOARD_Y + BOARD_PX + 5),
                  COL_BORDER);

    int checkKingSq = inCheck(g.pos) ? g.pos.kingSq[g.pos.side] : -1;

    for (int row = 0; row < 8; ++row) {
        for (int col = 0; col < 8; ++col) {
            int f = g.flip ? (7 - col) : col;
            int r = g.flip ? row : (7 - row);
            int sq = r * 8 + f;
            bool light = ((col + row) & 1) == 0;
            COLORREF base = light ? COL_LIGHT_SQ : COL_DARK_SQ;
            COLORREF fill = base;

            if (moveValid(g.lastMove) && (sq == g.lastMove.from || sq == g.lastMove.to)) {
                fill = blend(fill, COL_YELLOW, 0.30);
            }
            if (sq == g.selected) {
                fill = blend(fill, COL_BLUE, 0.42);
            }
            if (sq == checkKingSq) {
                fill = blend(fill, COL_RED, 0.55);
            }

            RECT sr = squareRect(sq);
            fillRectColor(dc, sr, fill);

            COLORREF coordCol = light ? COL_LIGHT_COORD : COL_DARK_COORD;
            if (row == 7) {
                wchar_t ch[2] = { static_cast<wchar_t>(L'a' + f), 0 };
                paintText(dc, ch, makeRect(sr.left + 4, sr.bottom - 20, sr.right - 5, sr.bottom - 1),
                          g.fCoord, coordCol, DT_RIGHT | DT_BOTTOM | DT_SINGLELINE);
            }
            if (col == 0) {
                wchar_t ch[2] = { static_cast<wchar_t>(L'1' + r), 0 };
                paintText(dc, ch, makeRect(sr.left + 5, sr.top + 2, sr.right - 4, sr.top + 20),
                          g.fCoord, coordCol, DT_LEFT | DT_TOP | DT_SINGLELINE);
            }
        }
    }

    for (int sq = 0; sq < 64; ++sq) {
        int pc = g.pos.board[sq];
        if (pc == 0) continue;
        int color = pieceColor(pc);
        int type = pieceType(pc);
        paintPieceGlyph(dc, kPieceGlyph[color][type], squareRect(sq), color, g.fPiece, false);
    }

    for (int sq : g.legalTargets) {
        paintLegalMarker(dc, sq);
    }

    if (checkKingSq >= 0) {
        RECT kr = squareRect(checkKingSq);
        RECT inner{ kr.left + 2, kr.top + 2, kr.right - 2, kr.bottom - 2 };
        HPEN pen = CreatePen(PS_SOLID, 3, COL_RED);
        HBRUSH nullBr = (HBRUSH)GetStockObject(NULL_BRUSH);
        HPEN oldPen = (HPEN)SelectObject(dc, pen);
        HBRUSH oldBr = (HBRUSH)SelectObject(dc, nullBr);
        RoundRect(dc, inner.left, inner.top, inner.right, inner.bottom, 10, 10);
        SelectObject(dc, oldPen);
        SelectObject(dc, oldBr);
        DeleteObject(pen);
    }
}

void paintPromotion(HDC dc) {
    static const int kOpts[4] = { QUEEN, ROOK, BISHOP, KNIGHT };
    RECT r0 = promoOptionRect(0);
    RECT r3 = promoOptionRect(3);
    RECT panel{ r0.left - 18, r0.top - 44, r3.right + 18, r0.bottom + 18 };
    paintPanel(dc, panel, COL_PANEL, COL_GREEN, 14);
    paintText(dc, L"CHOOSE PROMOTION",
              makeRect(r0.left, r0.top - 34, r3.right, r0.top - 8),
              g.fCard, COL_GREEN, DT_CENTER | DT_VCENTER | DT_SINGLELINE);

    for (int i = 0; i < 4; ++i) {
        RECT r = promoOptionRect(i);
        paintPanel(dc, r, COL_PANEL2, COL_BORDER, 10);
        paintPieceGlyph(dc, kPieceGlyph[g.humanColor][kOpts[i]], r,
                        g.humanColor, g.fPiece, true);
    }
}

void paintStatus(HDC dc) {
    RECT card = makeRect(PANEL_X, 24, PANEL_X + PANEL_W, 100);
    paintPanel(dc, card, COL_PANEL, COL_BORDER);

    std::wstring status;
    COLORREF statusCol = COL_TEXT;
    if (g.gameOver) {
        status = widen(g.result);
        if (g.result.find("Checkmate") != std::string::npos) {
            statusCol = (g.pos.side != g.humanColor) ? COL_GREEN : COL_RED;
        } else {
            statusCol = COL_YELLOW;
        }
    } else if (g.searching) {
        int dots = static_cast<int>((GetTickCount64() / 350) % 4);
        status = std::wstring(L"Aether is thinking") + std::wstring(dots, L'.');
        statusCol = COL_BLUE;
    } else if (g.pos.side == g.humanColor) {
        status = inCheck(g.pos) ? L"Your move \u2014 check!" : L"Your move";
        statusCol = COL_GREEN;
    } else {
        status = L"Aether's turn";
        statusCol = COL_YELLOW;
    }

    paintText(dc, status, makeRect(PANEL_X + 16, 30, PANEL_X + PANEL_W - 16, 66),
              g.fStatus, statusCol, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

    std::wstring sub = std::wstring(g.pos.side == WHITE ? L"White" : L"Black") +
                       L" to move  \u00b7  Move " + std::to_wstring(g.pos.fullmove) +
                       L"  \u00b7  You: " + (g.humanColor == WHITE ? L"White" : L"Black");
    paintText(dc, sub, makeRect(PANEL_X + 16, 68, PANEL_X + PANEL_W - 16, 96),
              g.fSmall, COL_MUTED, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
}

void paintEvalBar(HDC dc, const std::wstring& evalStr, double whiteFrac) {
    RECT bar = makeRect(PANEL_X, 112, PANEL_X + PANEL_W, 140);
    fillRectColor(dc, bar, COL_PANEL2);
    int split = bar.left + static_cast<int>((bar.right - bar.left) * whiteFrac);
    fillRectColor(dc, makeRect(bar.left, bar.top, split, bar.bottom), RGB(228, 234, 242));
    paintBorder(dc, bar, COL_BORDER, 6);

    int mid = (bar.left + bar.right) / 2;
    HPEN tick = CreatePen(PS_SOLID, 1, COL_MUTED);
    HPEN oldPen = (HPEN)SelectObject(dc, tick);
    MoveToEx(dc, mid, bar.top + 2, nullptr);
    LineTo(dc, mid, bar.bottom - 2);
    SelectObject(dc, oldPen);
    DeleteObject(tick);

    paintPanel(dc, makeRect(mid - 46, bar.top + 3, mid + 46, bar.bottom - 3),
               COL_BG, COL_BORDER, 9);
    paintText(dc, evalStr, makeRect(mid - 44, bar.top + 3, mid + 44, bar.bottom - 3),
              g.fEval, COL_TEXT, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
}

void paintLiveCard(HDC dc, const EvalView& ev, const std::wstring& evalStr) {
    paintPanel(dc, makeRect(PANEL_X, 152, PANEL_X + PANEL_W, 396), COL_PANEL, COL_BORDER);
    paintText(dc, L"ENGINE \u2014 LIVE",
              makeRect(PANEL_X + 14, 158, PANEL_X + PANEL_W - 14, 178),
              g.fCard, COL_BLUE, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

    std::wstring depthStr = ev.depth > 0
        ? (std::to_wstring(ev.depth) + L" / 64")
        : (g.searching ? L"searching\u2026" : L"\u2014");
    std::wstring nodesStr = ev.nodes > 0 ? widen(formatUInt(ev.nodes)) : L"\u2014";
    std::wstring speedStr = ev.nps > 0 ? formatSpeed(ev.nps) : L"\u2014";
    std::wstring timeStr = (ev.timeMs > 0 || g.searching) ? formatSeconds(ev.timeMs) : L"\u2014";

    struct Row { const wchar_t* label; std::wstring value; };
    Row rows[5] = {
        { L"Depth", depthStr },
        { L"Eval (White)", evalStr },
        { L"Nodes", nodesStr },
        { L"Speed", speedStr },
        { L"Time", timeStr }
    };
    for (int i = 0; i < 5; ++i) {
        int y = 184 + i * 21;
        paintText(dc, rows[i].label, makeRect(PANEL_X + 14, y, PANEL_X + 160, y + 20),
                  g.fLabel, COL_MUTED, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        paintText(dc, rows[i].value, makeRect(PANEL_X + 160, y, PANEL_X + PANEL_W - 14, y + 20),
                  g.fValue, (i == 1) ? COL_GREEN : COL_TEXT,
                  DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
    }

    paintText(dc, L"PV (principal variation)",
              makeRect(PANEL_X + 14, 292, PANEL_X + PANEL_W - 14, 310),
              g.fSmall, COL_MUTED, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    std::wstring pv = ev.pv.empty() ? L"\u2014" : ev.pv;
    paintText(dc, pv, makeRect(PANEL_X + 14, 310, PANEL_X + PANEL_W - 14, 364),
              g.fSmall, COL_TEXT, DT_LEFT | DT_TOP | DT_WORDBREAK);

    paintText(dc, L"AetherNet 768\u2192128\u219264\u21921  \u00b7  Adam + L2 + best checkpoint",
              makeRect(PANEL_X + 14, 370, PANEL_X + PANEL_W - 14, 390),
              g.fSmall, COL_MUTED, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
}

void paintMovesCard(HDC dc) {
    paintPanel(dc, makeRect(PANEL_X, 408, PANEL_X + PANEL_W, 600), COL_PANEL, COL_BORDER);
    paintText(dc, L"MOVES",
              makeRect(PANEL_X + 14, 414, PANEL_X + PANEL_W - 14, 434),
              g.fCard, COL_PURPLE, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

    if (g.san.empty()) {
        paintText(dc, L"No moves yet",
                  makeRect(PANEL_X + 14, 440, PANEL_X + PANEL_W - 14, 462),
                  g.fMoves, COL_MUTED, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        return;
    }

    int totalPairs = (static_cast<int>(g.san.size()) + 1) / 2;
    int maxLines = 7;
    int start = std::max(0, totalPairs - maxLines);
    for (int i = 0; i < maxLines && start + i < totalPairs; ++i) {
        int n = start + i;
        std::wstring line = std::to_wstring(n + 1) + L". " + widen(g.san[2 * n]);
        if (static_cast<size_t>(2 * n + 1) < g.san.size()) {
            line += L"   " + widen(g.san[2 * n + 1]);
        }
        int y = 438 + i * 21;
        paintText(dc, line, makeRect(PANEL_X + 14, y, PANEL_X + PANEL_W - 14, y + 20),
                  g.fMoves, COL_TEXT, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    }
}

void paintButtons(HDC dc) {
    std::wstring labels[4];
    labels[0] = L"New Game  [N]";
    labels[1] = L"Undo  [U]";
    labels[2] = (g.humanColor == WHITE) ? L"Play as Black  [S]" : L"Play as White  [S]";
    labels[3] = L"Time: " + formatThinkTime(g.thinkMs) + L"  [T]";

    COLORREF colors[4] = {
        COL_GREEN,
        g.moves.empty() ? COL_MUTED : COL_TEXT,
        COL_TEXT,
        COL_YELLOW
    };
    for (int i = 0; i < 4; ++i) {
        paintPanel(dc, g.buttons[i].rc, COL_BUTTON, COL_BUTTON_BORDER, 10);
        paintText(dc, labels[i], g.buttons[i].rc, g.fBtn, colors[i],
                  DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    }
}

void paintScene(HDC dc) {
    fillRectColor(dc, makeRect(0, 0, CLIENT_W, CLIENT_H), COL_BG);
    EvalView ev = getEvalView();
    std::wstring evalStr = formatEvalWhite(ev);
    double whiteFrac = 0.5;

    if (g.gameOver) {
        if (g.result.find("Checkmate") != std::string::npos) {
            bool whiteWins = (g.pos.side == BLACK);
            whiteFrac = whiteWins ? 0.97 : 0.03;
            evalStr = whiteWins ? L"1-0" : L"0-1";
        } else {
            whiteFrac = 0.5;
            evalStr = L"\u00bd-\u00bd";
        }
    } else if (ev.mate > 0) {
        whiteFrac = 0.97;
    } else if (ev.mate < 0) {
        whiteFrac = 0.03;
    } else {
        double cp = static_cast<double>(ev.whiteCp);
        double frac = 1.0 / (1.0 + std::exp(-std::clamp(cp / 250.0, -8.0, 8.0)));
        whiteFrac = std::clamp(frac, 0.04, 0.96);
    }

    paintHeader(dc);
    paintBoard(dc);
    if (g.promo.active) paintPromotion(dc);
    paintStatus(dc);
    paintEvalBar(dc, evalStr, whiteFrac);
    paintLiveCard(dc, ev, evalStr);
    paintMovesCard(dc);
    paintButtons(dc);
}

void paintWindow(HWND hwnd) {
    PAINTSTRUCT ps{};
    RECT client;
    GetClientRect(hwnd, &client);
    int w = client.right - client.left;
    int h = client.bottom - client.top;
    if (w <= 0 || h <= 0) return;

    HDC hdc = BeginPaint(hwnd, &ps);
    HDC mem = CreateCompatibleDC(hdc);
    HBITMAP bmp = CreateCompatibleBitmap(hdc, w, h);
    HBITMAP old = (HBITMAP)SelectObject(mem, bmp);
    paintScene(mem);
    BitBlt(hdc, 0, 0, w, h, mem, 0, 0, SRCCOPY);
    SelectObject(mem, old);
    DeleteObject(bmp);
    DeleteDC(mem);
    EndPaint(hwnd, nullptr);
}

} // namespace

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
        case WM_CREATE:
            g_hwnd = hwnd;
            createFonts();
            layoutButtons();
            SetTimer(hwnd, 1, 90, nullptr);
            newGame();
            return 0;

        case WM_ERASEBKGND:
            return 1;

        case WM_PAINT:
            paintWindow(hwnd);
            return 0;

        case WM_TIMER:
            if (g.searching) InvalidateRect(hwnd, nullptr, FALSE);
            return 0;

        case WM_APP_ENGINE_MOVE:
            onEngineMove(static_cast<uint64_t>(wParam));
            return 0;

        case WM_LBUTTONDOWN: {
            int x = static_cast<short>(LOWORD(lParam));
            int y = static_cast<short>(HIWORD(lParam));
            if (x >= BOARD_X && x < BOARD_X + BOARD_PX &&
                y >= BOARD_Y && y < BOARD_Y + BOARD_PX) {
                handleBoardClick(x, y);
            } else {
                for (const UIButton& b : g.buttons) {
                    if (PtInRect(&b.rc, POINT{ x, y })) {
                        handleButton(b.id);
                        break;
                    }
                }
            }
            return 0;
        }

        case WM_KEYDOWN: {
            if (lParam & 0x40000000) return 0;
            if (wParam == VK_ESCAPE) {
                if (g.promo.active) {
                    g.promo.active = false;
                    g.promo.moves.clear();
                } else {
                    clearSelection();
                }
                InvalidateRect(hwnd, nullptr, FALSE);
                return 0;
            }
            if (g.promo.active) return 0;
            switch (wParam) {
                case 'N': newGame(); break;
                case 'U': undoMove(); break;
                case 'S':
                    g.humanColor ^= 1;
                    g.flip = (g.humanColor == BLACK);
                    newGame();
                    break;
                case 'T': cycleThinkTime(); break;
                default: return DefWindowProcW(hwnd, msg, wParam, lParam);
            }
            return 0;
        }

        case WM_DESTROY:
            KillTimer(hwnd, 1);
            cancelSearch();
            destroyFonts();
            g_hwnd = nullptr;
            PostQuitMessage(0);
            return 0;

        default:
            return DefWindowProcW(hwnd, msg, wParam, lParam);
    }
}

int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE, LPSTR, int nCmdShow) {
    SetProcessDPIAware();
    initAether();
    g.ctx = std::make_unique<SearchContext>();

    WNDCLASSW wc{};
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInstance;
    wc.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)GetStockObject(BLACK_BRUSH);
    wc.lpszClassName = L"AetherNetGuiClass";
    if (!RegisterClassW(&wc)) return 1;

    DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    RECT rc{ 0, 0, CLIENT_W, CLIENT_H };
    AdjustWindowRect(&rc, style, FALSE);

    HWND hwnd = CreateWindowW(wc.lpszClassName,
                              L"Aether 1.0 Flash \u2014 Neural Chess Engine",
                              style, CW_USEDEFAULT, CW_USEDEFAULT,
                              rc.right - rc.left, rc.bottom - rc.top,
                              nullptr, nullptr, hInstance, nullptr);
    if (!hwnd) return 1;

    ShowWindow(hwnd, nCmdShow);
    UpdateWindow(hwnd);

    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    return static_cast<int>(msg.wParam);
}
