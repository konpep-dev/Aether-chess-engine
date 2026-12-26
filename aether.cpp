// Aether 1.0 Flash — UCI front end (neural evaluation via aether_nn_weights.hpp)
// Build: g++ -O3 -std=c++17 -Wall -Wextra -o aether.exe aether.cpp
//        cl /std:c++17 /O2 /W4 /permissive- aether.cpp

#include "aether_core.hpp"

#include <chrono>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace aether;

namespace {

std::mutex g_outMutex;

void outLine(const std::string& s) {
    std::lock_guard<std::mutex> lock(g_outMutex);
    std::cout << s << std::endl;
}

void runSearch(Position pos, int maxDepth, long long timeLimitMs, SearchContext& ctx) {
    ctx.nodes = 0;
    ctx.liveNodes.store(0, std::memory_order_relaxed);
    ctx.timeLimitMs = timeLimitMs;
    ctx.start = std::chrono::steady_clock::now();
    ctx.path.clear();
    ctx.path.push_back(pos.hash);
    std::memset(ctx.killers, 0, sizeof(ctx.killers));
    std::memset(ctx.history, 0, sizeof(ctx.history));

    std::vector<Move> legal;
    generateLegalMoves(pos, legal);
    if (legal.empty()) {
        outLine("bestmove 0000");
        return;
    }

    Move bestOverall = legal[0];
    for (int depth = 1; depth <= maxDepth; ++depth) {
        if (timeLimitMs > 0 && ctx.timeUp()) break;
        Move iterBest{};
        int score = searchRoot(pos, depth, ctx, iterBest);
        if (ctx.stopped()) break;
        if (moveValid(iterBest)) bestOverall = iterBest;

        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - ctx.start).count();
        long long nps = (elapsed > 0)
            ? static_cast<long long>((ctx.nodes * 1000ULL) / static_cast<uint64_t>(elapsed))
            : 0;

        std::vector<Move> pv = extractPV(pos, ctx, 12);
        std::string pvStr = pvToUCI(pv);
        if (pvStr.empty()) pvStr = moveToUCI(bestOverall);

        std::ostringstream line;
        line << "info depth " << depth << " score ";
        if (score > MATE_IN_MAX) {
            int plies = MATE - score;
            line << "mate " << ((plies + 1) / 2);
        } else if (score < -MATE_IN_MAX) {
            int plies = MATE + score;
            line << "mate -" << ((plies + 1) / 2);
        } else {
            line << "cp " << score;
        }
        line << " nodes " << ctx.nodes
             << " nps " << nps
             << " time " << elapsed
             << " pv " << pvStr;
        outLine(line.str());

        if (timeLimitMs > 0 && ctx.timeUp()) break;
    }

    outLine("bestmove " + moveToUCI(bestOverall));
}

uint64_t perftDivide(Position pos, int depth) {
    return perft(pos, depth);
}

} // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    initAether();

    SearchContext ctx;
    Position pos = startPosition();
    std::thread searchThread;

    auto stopAndJoin = [&ctx, &searchThread]() {
        if (searchThread.joinable()) {
            ctx.stop.store(true, std::memory_order_relaxed);
            searchThread.join();
        }
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream iss(line);
        std::string token;
        if (!(iss >> token)) continue;

        if (token == "uci") {
            outLine("id name Aether 1.0 Flash");
            outLine("id author olliE");
            outLine("option name Eval type string default AetherNet 768-128-64-1");
            outLine("uciok");
        } else if (token == "isready") {
            outLine("readyok");
        } else if (token == "ucinewgame") {
            stopAndJoin();
            std::fill(ctx.tt.begin(), ctx.tt.end(), TTEntry{});
            pos = startPosition();
        } else if (token == "position") {
            stopAndJoin();
            std::string kind;
            iss >> kind;
            std::vector<std::string> toks;
            std::string w;
            while (iss >> w) toks.push_back(w);
            size_t idx = 0;
            if (kind == "startpos") {
                pos = startPosition();
                if (idx < toks.size() && toks[idx] == "moves") ++idx;
            } else if (kind == "fen") {
                std::string fen;
                while (idx < toks.size() && toks[idx] != "moves") {
                    if (!fen.empty()) fen += ' ';
                    fen += toks[idx];
                    ++idx;
                }
                pos = parseFEN(fen);
                if (idx < toks.size() && toks[idx] == "moves") ++idx;
            }
            for (; idx < toks.size(); ++idx) {
                applyUCIMove(pos, toks[idx]);
            }
        } else if (token == "go") {
            stopAndJoin();
            std::vector<std::string> toks;
            std::string w;
            while (iss >> w) toks.push_back(w);

            int maxDepth = -1;
            long long movetime = -1;
            long long wtime = -1, btime = -1;
            long long winc = 0, binc = 0;
            int movestogo = 0;
            bool infinite = false;

            for (size_t i = 0; i < toks.size(); ++i) {
                const std::string& t = toks[i];
                if (t == "depth" && i + 1 < toks.size()) {
                    maxDepth = std::atoi(toks[++i].c_str());
                } else if (t == "movetime" && i + 1 < toks.size()) {
                    movetime = std::atoll(toks[++i].c_str());
                } else if (t == "wtime" && i + 1 < toks.size()) {
                    wtime = std::atoll(toks[++i].c_str());
                } else if (t == "btime" && i + 1 < toks.size()) {
                    btime = std::atoll(toks[++i].c_str());
                } else if (t == "winc" && i + 1 < toks.size()) {
                    winc = std::atoll(toks[++i].c_str());
                } else if (t == "binc" && i + 1 < toks.size()) {
                    binc = std::atoll(toks[++i].c_str());
                } else if (t == "movestogo" && i + 1 < toks.size()) {
                    movestogo = std::atoi(toks[++i].c_str());
                } else if (t == "infinite") {
                    infinite = true;
                }
            }

            long long timeLimit = 0;
            if (movetime > 0) {
                timeLimit = movetime;
            } else if ((pos.side == WHITE && wtime >= 0) || (pos.side == BLACK && btime >= 0)) {
                long long left = (pos.side == WHITE) ? wtime : btime;
                long long inc = (pos.side == WHITE) ? winc : binc;
                int mtg = (movestogo > 0) ? movestogo : 30;
                long long alloc = left / mtg + inc * 3 / 4;
                if (alloc > left - 20) alloc = left - 20;
                if (alloc < 1) alloc = 1;
                timeLimit = alloc;
            }

            if (maxDepth < 1) {
                if (timeLimit > 0 || infinite) maxDepth = 64;
                else maxDepth = 6;
            }
            if (maxDepth > 64) maxDepth = 64;

            Position searchPos = pos;
            ctx.resetSearch();
            searchThread = std::thread([&ctx, searchPos, maxDepth, timeLimit]() {
                runSearch(searchPos, maxDepth, timeLimit, ctx);
            });
        } else if (token == "stop") {
            stopAndJoin();
        } else if (token == "quit") {
            stopAndJoin();
            break;
        } else if (token == "perft") {
            stopAndJoin();
            int depth = 4;
            iss >> depth;
            uint64_t nodes = perftDivide(pos, depth);
            outLine("perft " + std::to_string(depth) + " nodes " + std::to_string(nodes));
        } else if (token == "setoption" || token == "ponderhit") {
            // No selectable options; accepted silently.
        }
    }

    stopAndJoin();
    return 0;
}
