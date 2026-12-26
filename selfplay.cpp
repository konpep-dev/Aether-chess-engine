// Aether 1.0 Flash - self-play data collection
// Plays a number of games with the trained AetherNet evaluator and writes
// positions + evaluations to data/selfplay.csv for future training/analysis.
// Build: g++ -O3 -std=c++17 -Wall -Wextra -o selfplay.exe selfplay.cpp
// Run:   .\\selfplay.exe [games] [maxPlies] [timeMs]

#include "aether_core.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace aether;

namespace {

std::string toFEN(const Position& p) {
    std::string s;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            int sq = r * 8 + f;
            int pc = p.board[sq];
            if (pc == 0) {
                ++empty;
            } else {
                if (empty > 0) {
                    s += static_cast<char>('0' + empty);
                    empty = 0;
                }
                char ch = '?';
                switch (pieceType(pc)) {
                    case PAWN: ch = 'p'; break;
                    case KNIGHT: ch = 'n'; break;
                    case BISHOP: ch = 'b'; break;
                    case ROOK: ch = 'r'; break;
                    case QUEEN: ch = 'q'; break;
                    case KING: ch = 'k'; break;
                    default: ch = '?'; break;
                }
                if (pieceColor(pc) == WHITE) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
                s += ch;
            }
        }
        if (empty > 0) s += static_cast<char>('0' + empty);
        if (r > 0) s += '/';
    }
    s += (p.side == WHITE) ? " w " : " b ";
    std::string castle;
    if (p.castling & 1) castle += 'K';
    if (p.castling & 2) castle += 'Q';
    if (p.castling & 4) castle += 'k';
    if (p.castling & 8) castle += 'q';
    if (castle.empty()) castle = "-";
    s += castle + " ";
    if (p.ep >= 0) {
        int f = p.ep & 7;
        int r = p.ep >> 3;
        s += static_cast<char>('a' + f);
        s += static_cast<char>('1' + r);
    } else {
        s += "-";
    }
    s += " " + std::to_string(p.halfmove) + " " + std::to_string(p.fullmove);
    return s;
}

} // namespace

int main(int argc, char** argv) {
    int games = (argc >= 2) ? std::atoi(argv[1]) : 20;
    int maxPlies = (argc >= 3) ? std::atoi(argv[2]) : 120;
    long long timeMs = (argc >= 4) ? std::atoll(argv[3]) : 80;

    initAether();
    SearchContext ctx;

    std::filesystem::create_directories("data");

    std::ofstream posCsv("data/selfplay.csv");
    posCsv << "game,ply,fen,side_to_move,classical_cp,nn_cp,move_played\n";

    std::ofstream gameCsv("data/selfplay_games.csv");
    gameCsv << "game,result,plies,moves\n";

    int totalPositions = 0;
    for (int g = 0; g < games; ++g) {
        Position pos = startPosition();
        std::vector<Move> played;
        std::string result = "*";
        int plies = 0;
        for (int ply = 0; ply < maxPlies; ++ply) {
            std::vector<Move> legal;
            generateLegalMoves(pos, legal);
            if (legal.empty()) {
                result = inCheck(pos) ? ((pos.side == WHITE) ? "0-1" : "1-0") : "1/2-1/2";
                break;
            }
            if (pos.halfmove >= 100) {
                result = "1/2-1/2";
                break;
            }

            // search best move
            ctx.resetSearch();
            ctx.timeLimitMs = timeMs;
            ctx.start = std::chrono::steady_clock::now();
            ctx.path.clear();
            ctx.path.push_back(pos.hash);

            Move best{};
            int score = searchRoot(pos, 6, ctx, best);
            (void)score;
            if (!moveValid(best)) best = legal[0];
            std::string uci = moveToUCI(best);

            // record position (every 2 plies after ply 4)
            if (ply >= 4 && (ply % 2 == 0)) {
                int cls = evaluateClassical(pos);
                int nn = evaluate(pos);
                posCsv << (g + 1) << "," << ply << ",\"" << toFEN(pos) << "\","
                       << (pos.side == WHITE ? "w" : "b") << "," << cls << "," << nn
                       << "," << uci << "\n";
                ++totalPositions;
            }

            pos = makeMove(pos, best);
            played.push_back(best);
            ++plies;

            std::vector<Move> legal2;
            generateLegalMoves(pos, legal2);
            if (legal2.empty()) {
                result = inCheck(pos) ? ((pos.side == WHITE) ? "0-1" : "1-0") : "1/2-1/2";
                break;
            }
            if (pos.halfmove >= 100) {
                result = "1/2-1/2";
                break;
            }
        }
        if (result == "*") result = "1/2-1/2";

        std::string movesStr;
        for (size_t i = 0; i < played.size(); ++i) {
            if (i) movesStr += " ";
            movesStr += moveToUCI(played[i]);
        }
        gameCsv << (g + 1) << "," << result << "," << plies << ",\"" << movesStr << "\"\n";
        std::cout << "game " << (g + 1) << "/" << games << "  result=" << result
                  << "  plies=" << plies << "\n";
    }

    posCsv.close();
    gameCsv.close();
    std::cout << "collected " << totalPositions << " positions from " << games << " games\n";
    std::cout << "wrote data/selfplay.csv and data/selfplay_games.csv\n";
    return 0;
}