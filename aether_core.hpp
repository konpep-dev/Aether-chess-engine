// Aether core — chess rules, evaluation, search. C++17.
// Shared by the UCI front end, the Win32 GUI and the NN trainer.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace aether {

enum Color : int { WHITE = 0, BLACK = 1 };

enum PieceType : int {
    NO_PIECE = 0,
    PAWN = 1,
    KNIGHT = 2,
    BISHOP = 3,
    ROOK = 4,
    QUEEN = 5,
    KING = 6
};

enum MoveFlag : uint8_t {
    FLAG_NORMAL = 0,
    FLAG_DOUBLE = 1,
    FLAG_EP = 2,
    FLAG_KCASTLE = 4,
    FLAG_QCASTLE = 8
};

enum TTFlag : uint8_t {
    TT_NONE = 0,
    TT_EXACT = 1,
    TT_UPPER = 2,
    TT_LOWER = 3
};

inline constexpr int INF = 32000;
inline constexpr int MATE = 30000;
inline constexpr int MATE_IN_MAX = MATE - 1000;
inline constexpr int MAX_PLY = 64;
inline constexpr size_t TT_SIZE = 1u << 20;

struct Move {
    uint8_t from = 0;
    uint8_t to = 0;
    uint8_t promo = 0;
    uint8_t flags = 0;
};

struct TTEntry {
    uint64_t key = 0;
    Move best{};
    int16_t score = 0;
    int16_t depth = 0;
    uint8_t flag = TT_NONE;
};

inline Move mkMove(int from, int to, int promo, int flags) {
    Move m;
    m.from = static_cast<uint8_t>(from);
    m.to = static_cast<uint8_t>(to);
    m.promo = static_cast<uint8_t>(promo);
    m.flags = static_cast<uint8_t>(flags);
    return m;
}

inline uint32_t moveKey(const Move& m) {
    return static_cast<uint32_t>(m.from) |
           (static_cast<uint32_t>(m.to) << 6) |
           (static_cast<uint32_t>(m.promo) << 12) |
           (static_cast<uint32_t>(m.flags) << 16);
}

inline bool moveValid(const Move& m) {
    return m.from != 0 || m.to != 0;
}

inline bool sameMove(const Move& a, const Move& b) {
    return moveKey(a) == moveKey(b);
}

struct Position {
    int8_t board[64];
    uint8_t side;
    uint8_t castling;
    int8_t ep;
    uint16_t halfmove;
    uint16_t fullmove;
    int8_t kingSq[2];
    uint64_t hash;

    Position()
        : side(WHITE), castling(0), ep(-1), halfmove(0), fullmove(1), hash(0) {
        std::memset(board, 0, sizeof(board));
        kingSq[0] = -1;
        kingSq[1] = -1;
    }
};

inline uint64_t Z_PIECE[2][6][64];
inline uint64_t Z_SIDE;
inline uint64_t Z_CASTLE[16];
inline uint64_t Z_EP[64];

inline uint64_t KNIGHT_ATT[64];
inline uint64_t KING_ATT[64];

inline const int PIECE_VALUE[7] = {0, 100, 320, 330, 500, 900, 0};

inline const int PAWN_PST[64] = {
      0,   0,   0,   0,   0,   0,   0,   0,
      5,  10,  10, -20, -20,  10,  10,   5,
      5,  -5, -10,   0,   0, -10,  -5,   5,
      0,   0,   0,  20,  20,   0,   0,   0,
      5,   5,  10,  25,  25,  10,   5,   5,
     10,  10,  20,  30,  30,  20,  10,  10,
     50,  50,  50,  50,  50,  50,  50,  50,
      0,   0,   0,   0,   0,   0,   0,   0
};

inline const int KNIGHT_PST[64] = {
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20,   0,   5,   5,   0, -20, -40,
    -30,   5,  10,  15,  15,  10,   5, -30,
    -30,   0,  15,  20,  20,  15,   0, -30,
    -30,   5,  15,  20,  20,  15,   5, -30,
    -30,   0,  10,  15,  15,  10,   0, -30,
    -40, -20,   0,   0,   0,   0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50
};

inline const int BISHOP_PST[64] = {
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10,   5,   0,   0,   0,   0,   5, -10,
    -10,  10,  10,  10,  10,  10,  10, -10,
    -10,   0,  10,  10,  10,  10,   0, -10,
    -10,   5,   5,  10,  10,   5,   5, -10,
    -10,   0,   5,  10,  10,   5,   0, -10,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -20, -10, -10, -10, -10, -10, -10, -20
};

inline const int ROOK_PST[64] = {
      0,   0,   0,   5,   5,   0,   0,   0,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
      5,  10,  10,  10,  10,  10,  10,   5,
      0,   0,   0,   0,   0,   0,   0,   0
};

inline const int QUEEN_PST[64] = {
    -20, -10, -10,  -5,  -5, -10, -10, -20,
    -10,   0,   5,   0,   0,   0,   0, -10,
    -10,   5,   5,   5,   5,   5,   0, -10,
      0,   0,   5,   5,   5,   5,   0,  -5,
     -5,   0,   5,   5,   5,   5,   0,  -5,
    -10,   0,   5,   5,   5,   5,   0, -10,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -20, -10, -10,  -5,  -5, -10, -10, -20
};

inline const int KING_MID_PST[64] = {
     20,  30,  10,   0,   0,  10,  30,  20,
     20,  20,   0,   0,   0,   0,  20,  20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30
};

inline const int KING_END_PST[64] = {
    -50, -30, -30, -30, -30, -30, -30, -50,
    -30, -30,   0,   0,   0,   0, -30, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -20, -10,   0,   0, -10, -20, -30,
    -50, -40, -30, -20, -20, -30, -40, -50
};

inline int ctz64(uint64_t x) {
#ifdef _MSC_VER
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<int>(idx);
#else
    return __builtin_ctzll(x);
#endif
}

inline int popLSB(uint64_t& bits) {
    int sq = ctz64(bits);
    bits &= bits - 1;
    return sq;
}

inline uint64_t splitmix64(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline void initTables() {
    for (int sq = 0; sq < 64; ++sq) {
        int r = sq >> 3;
        int f = sq & 7;
        uint64_t kn = 0;
        uint64_t kg = 0;

        static const int kdr[8] = {1, 2, 2, 1, -1, -2, -2, -1};
        static const int kdf[8] = {2, 1, -1, -2, -2, -1, 1, 2};
        for (int i = 0; i < 8; ++i) {
            int nr = r + kdr[i];
            int nf = f + kdf[i];
            if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) {
                kn |= 1ULL << (nr * 8 + nf);
            }
        }

        for (int dr = -1; dr <= 1; ++dr) {
            for (int df = -1; df <= 1; ++df) {
                if (dr == 0 && df == 0) continue;
                int nr = r + dr;
                int nf = f + df;
                if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) {
                    kg |= 1ULL << (nr * 8 + nf);
                }
            }
        }

        KNIGHT_ATT[sq] = kn;
        KING_ATT[sq] = kg;
    }
}

inline void initZobrist() {
    uint64_t seed = 0xA37E4C9D51B2F803ULL;
    for (int c = 0; c < 2; ++c) {
        for (int t = 0; t < 6; ++t) {
            for (int sq = 0; sq < 64; ++sq) {
                Z_PIECE[c][t][sq] = splitmix64(seed);
            }
        }
    }
    Z_SIDE = splitmix64(seed);
    for (int i = 0; i < 16; ++i) Z_CASTLE[i] = splitmix64(seed);
    for (int i = 0; i < 64; ++i) Z_EP[i] = splitmix64(seed);
}

inline void initAether() {
    initTables();
    initZobrist();
}

inline uint64_t pkey(int piece, int sq) {
    int c = piece > 0 ? WHITE : BLACK;
    int t = std::abs(piece) - 1;
    return Z_PIECE[c][t][sq];
}

inline int pieceColor(int piece) {
    return piece > 0 ? WHITE : BLACK;
}

inline int pieceType(int piece) {
    return std::abs(piece);
}

inline void recomputeHash(Position& p) {
    p.hash = 0;
    for (int sq = 0; sq < 64; ++sq) {
        int pc = p.board[sq];
        if (pc != 0) p.hash ^= pkey(pc, sq);
    }
    if (p.side == BLACK) p.hash ^= Z_SIDE;
    p.hash ^= Z_CASTLE[p.castling & 15];
    if (p.ep >= 0 && p.ep < 64) p.hash ^= Z_EP[p.ep];
}

inline Position parseFEN(const std::string& fen) {
    Position p;
    std::istringstream iss(fen);
    std::string boardStr, sideStr, castleStr, epStr;
    int half = 0;
    int full = 1;
    iss >> boardStr >> sideStr >> castleStr >> epStr;
    iss >> half >> full;

    int rank = 7;
    int file = 0;
    for (char ch : boardStr) {
        if (ch == '/') {
            --rank;
            file = 0;
        } else if (ch >= '1' && ch <= '8') {
            file += ch - '0';
        } else {
            int pc = 0;
            switch (ch) {
                case 'P': pc = PAWN; break;
                case 'N': pc = KNIGHT; break;
                case 'B': pc = BISHOP; break;
                case 'R': pc = ROOK; break;
                case 'Q': pc = QUEEN; break;
                case 'K': pc = KING; break;
                case 'p': pc = -PAWN; break;
                case 'n': pc = -KNIGHT; break;
                case 'b': pc = -BISHOP; break;
                case 'r': pc = -ROOK; break;
                case 'q': pc = -QUEEN; break;
                case 'k': pc = -KING; break;
                default: pc = 0; break;
            }
            if (pc != 0 && rank >= 0 && rank < 8 && file >= 0 && file < 8) {
                int sq = rank * 8 + file;
                p.board[sq] = static_cast<int8_t>(pc);
                if (pc == KING) p.kingSq[WHITE] = static_cast<int8_t>(sq);
                else if (pc == -KING) p.kingSq[BLACK] = static_cast<int8_t>(sq);
            }
            ++file;
        }
    }

    p.side = (sideStr == "b") ? BLACK : WHITE;

    p.castling = 0;
    if (castleStr.find('K') != std::string::npos) p.castling |= 1;
    if (castleStr.find('Q') != std::string::npos) p.castling |= 2;
    if (castleStr.find('k') != std::string::npos) p.castling |= 4;
    if (castleStr.find('q') != std::string::npos) p.castling |= 8;

    p.ep = -1;
    if (epStr.size() >= 2 && epStr[0] >= 'a' && epStr[0] <= 'h' &&
        epStr[1] >= '1' && epStr[1] <= '8') {
        int f = epStr[0] - 'a';
        int r = epStr[1] - '1';
        p.ep = static_cast<int8_t>(r * 8 + f);
    }

    p.halfmove = static_cast<uint16_t>(std::max(0, half));
    p.fullmove = static_cast<uint16_t>(std::max(1, full));
    recomputeHash(p);
    return p;
}

inline Position startPosition() {
    return parseFEN("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
}

inline bool isSquareAttacked(const Position& p, int sq, int bySide) {
    if (sq < 0 || sq > 63) return false;
    int r = sq >> 3;
    int f = sq & 7;

    if (bySide == WHITE) {
        if (r > 0) {
            if (f > 0 && p.board[sq - 9] == PAWN) return true;
            if (f < 7 && p.board[sq - 7] == PAWN) return true;
        }
    } else {
        if (r < 7) {
            if (f > 0 && p.board[sq + 7] == -PAWN) return true;
            if (f < 7 && p.board[sq + 9] == -PAWN) return true;
        }
    }

    int knightPc = (bySide == WHITE) ? KNIGHT : -KNIGHT;
    uint64_t kn = KNIGHT_ATT[sq];
    while (kn) {
        int t = popLSB(kn);
        if (p.board[t] == knightPc) return true;
    }

    int kingPc = (bySide == WHITE) ? KING : -KING;
    uint64_t kg = KING_ATT[sq];
    while (kg) {
        int t = popLSB(kg);
        if (p.board[t] == kingPc) return true;
    }

    static const int DR[8] = {1, 1, -1, -1, 1, -1, 0, 0};
    static const int DF[8] = {1, -1, 1, -1, 0, 0, 1, -1};
    for (int d = 0; d < 8; ++d) {
        int rr = r + DR[d];
        int ff = f + DF[d];
        bool diagonal = (d < 4);
        while (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) {
            int t = rr * 8 + ff;
            int pc = p.board[t];
            if (pc != 0) {
                if (pieceColor(pc) == bySide) {
                    int type = pieceType(pc);
                    if (diagonal) {
                        if (type == BISHOP || type == QUEEN) return true;
                    } else {
                        if (type == ROOK || type == QUEEN) return true;
                    }
                }
                break;
            }
            rr += DR[d];
            ff += DF[d];
        }
    }
    return false;
}

inline bool inCheck(const Position& p) {
    return isSquareAttacked(p, p.kingSq[p.side], p.side ^ 1);
}

inline bool hasNonPawnMaterial(const Position& p, int side) {
    int want = (side == WHITE) ? 1 : -1;
    for (int sq = 0; sq < 64; ++sq) {
        int pc = p.board[sq];
        if (pc * want > 0) {
            int t = pieceType(pc);
            if (t == KNIGHT || t == BISHOP || t == ROOK || t == QUEEN) return true;
        }
    }
    return false;
}

inline Position makeMove(const Position& in, const Move& m) {
    Position p = in;
    int us = p.side;
    int from = m.from;
    int to = m.to;
    int moving = p.board[from];
    int movedType = pieceType(moving);

    if (p.ep >= 0) p.hash ^= Z_EP[p.ep];
    p.hash ^= Z_CASTLE[p.castling];

    int capturedSq = (m.flags & FLAG_EP) ? (to + (us == WHITE ? -8 : 8)) : to;
    int captured = p.board[capturedSq];
    if (captured != 0) {
        p.hash ^= pkey(captured, capturedSq);
        p.board[capturedSq] = 0;
    }

    p.hash ^= pkey(moving, from);
    p.board[from] = 0;

    int placed = moving;
    if (m.promo != 0) {
        placed = (us == WHITE) ? static_cast<int>(m.promo) : -static_cast<int>(m.promo);
    }
    p.board[to] = static_cast<int8_t>(placed);
    p.hash ^= pkey(placed, to);
    if (pieceType(placed) == KING) {
        p.kingSq[us] = static_cast<int8_t>(to);
    }

    if (m.flags & FLAG_KCASTLE) {
        int rookFrom = (us == WHITE) ? 7 : 63;
        int rookTo = (us == WHITE) ? 5 : 61;
        int rook = p.board[rookFrom];
        p.hash ^= pkey(rook, rookFrom);
        p.board[rookFrom] = 0;
        p.board[rookTo] = static_cast<int8_t>(rook);
        p.hash ^= pkey(rook, rookTo);
    } else if (m.flags & FLAG_QCASTLE) {
        int rookFrom = (us == WHITE) ? 0 : 56;
        int rookTo = (us == WHITE) ? 3 : 59;
        int rook = p.board[rookFrom];
        p.hash ^= pkey(rook, rookFrom);
        p.board[rookFrom] = 0;
        p.board[rookTo] = static_cast<int8_t>(rook);
        p.hash ^= pkey(rook, rookTo);
    }

    uint8_t rights = p.castling;
    if (movedType == KING) {
        rights &= static_cast<uint8_t>(us == WHITE ? ~3 : ~12);
    }
    if (from == 0 || to == 0) rights &= static_cast<uint8_t>(~2);
    if (from == 7 || to == 7) rights &= static_cast<uint8_t>(~1);
    if (from == 56 || to == 56) rights &= static_cast<uint8_t>(~8);
    if (from == 63 || to == 63) rights &= static_cast<uint8_t>(~4);
    p.castling = rights;
    p.hash ^= Z_CASTLE[p.castling];

    p.ep = -1;
    if (m.flags & FLAG_DOUBLE) {
        int epSq = (from + to) / 2;
        p.ep = static_cast<int8_t>(epSq);
        p.hash ^= Z_EP[epSq];
    }

    if (movedType == PAWN || captured != 0) p.halfmove = 0;
    else p.halfmove = static_cast<uint16_t>(p.halfmove + 1);
    if (us == BLACK) p.fullmove = static_cast<uint16_t>(p.fullmove + 1);

    p.side = static_cast<uint8_t>(us ^ 1);
    p.hash ^= Z_SIDE;
    return p;
}

inline Position makeNullMove(const Position& in) {
    Position p = in;
    if (p.ep >= 0) p.hash ^= Z_EP[p.ep];
    p.ep = -1;
    p.side = static_cast<uint8_t>(p.side ^ 1);
    p.hash ^= Z_SIDE;
    if (p.halfmove < 60000) p.halfmove = static_cast<uint16_t>(p.halfmove + 1);
    return p;
}

inline void generatePseudoMoves(const Position& p, std::vector<Move>& moves) {
    moves.clear();
    int us = p.side;

    for (int sq = 0; sq < 64; ++sq) {
        int pc = p.board[sq];
        if (pc == 0 || pieceColor(pc) != us) continue;
        int type = pieceType(pc);
        if (type == PAWN) {
            int dir = (us == WHITE) ? 8 : -8;
            int startRank = (us == WHITE) ? 1 : 6;
            int promoRank = (us == WHITE) ? 7 : 0;
            int rank = sq >> 3;
            int file = sq & 7;

            int one = sq + dir;
            if (one >= 0 && one < 64 && p.board[one] == 0) {
                if ((one >> 3) == promoRank) {
                    moves.push_back(mkMove(sq, one, QUEEN, 0));
                    moves.push_back(mkMove(sq, one, ROOK, 0));
                    moves.push_back(mkMove(sq, one, BISHOP, 0));
                    moves.push_back(mkMove(sq, one, KNIGHT, 0));
                } else {
                    moves.push_back(mkMove(sq, one, 0, 0));
                    if (rank == startRank) {
                        int two = sq + 2 * dir;
                        if (two >= 0 && two < 64 && p.board[two] == 0) {
                            moves.push_back(mkMove(sq, two, 0, FLAG_DOUBLE));
                        }
                    }
                }
            }

            for (int df = -1; df <= 1; df += 2) {
                int nf = file + df;
                if (nf < 0 || nf > 7) continue;
                int t = sq + dir + df;
                if (t < 0 || t > 63) continue;
                int target = p.board[t];
                if (target != 0 && pieceColor(target) != us) {
                    if ((t >> 3) == promoRank) {
                        moves.push_back(mkMove(sq, t, QUEEN, 0));
                        moves.push_back(mkMove(sq, t, ROOK, 0));
                        moves.push_back(mkMove(sq, t, BISHOP, 0));
                        moves.push_back(mkMove(sq, t, KNIGHT, 0));
                    } else {
                        moves.push_back(mkMove(sq, t, 0, 0));
                    }
                } else if (target == 0 && p.ep == t) {
                    moves.push_back(mkMove(sq, t, 0, FLAG_EP));
                }
            }
            continue;
        }

        if (type == KNIGHT || type == KING) {
            uint64_t bits = (type == KNIGHT) ? KNIGHT_ATT[sq] : KING_ATT[sq];
            while (bits) {
                int t = popLSB(bits);
                int target = p.board[t];
                if (target == 0 || pieceColor(target) != us) {
                    moves.push_back(mkMove(sq, t, 0, 0));
                }
            }
            if (type == KING) {
                int them = us ^ 1;
                if (us == WHITE) {
                    if ((p.castling & 1) && p.board[4] == KING && p.board[7] == ROOK &&
                        p.board[5] == 0 && p.board[6] == 0 &&
                        !isSquareAttacked(p, 4, them) &&
                        !isSquareAttacked(p, 5, them) &&
                        !isSquareAttacked(p, 6, them)) {
                        moves.push_back(mkMove(4, 6, 0, FLAG_KCASTLE));
                    }
                    if ((p.castling & 2) && p.board[4] == KING && p.board[0] == ROOK &&
                        p.board[1] == 0 && p.board[2] == 0 && p.board[3] == 0 &&
                        !isSquareAttacked(p, 4, them) &&
                        !isSquareAttacked(p, 3, them) &&
                        !isSquareAttacked(p, 2, them)) {
                        moves.push_back(mkMove(4, 2, 0, FLAG_QCASTLE));
                    }
                } else {
                    if ((p.castling & 4) && p.board[60] == -KING && p.board[63] == -ROOK &&
                        p.board[61] == 0 && p.board[62] == 0 &&
                        !isSquareAttacked(p, 60, them) &&
                        !isSquareAttacked(p, 61, them) &&
                        !isSquareAttacked(p, 62, them)) {
                        moves.push_back(mkMove(60, 62, 0, FLAG_KCASTLE));
                    }
                    if ((p.castling & 8) && p.board[60] == -KING && p.board[56] == -ROOK &&
                        p.board[57] == 0 && p.board[58] == 0 && p.board[59] == 0 &&
                        !isSquareAttacked(p, 60, them) &&
                        !isSquareAttacked(p, 59, them) &&
                        !isSquareAttacked(p, 58, them)) {
                        moves.push_back(mkMove(60, 58, 0, FLAG_QCASTLE));
                    }
                }
            }
            continue;
        }

        int rank = sq >> 3;
        int file = sq & 7;
        static const int DR[8] = {1, 1, -1, -1, 1, -1, 0, 0};
        static const int DF[8] = {1, -1, 1, -1, 0, 0, 1, -1};
        int dstart = (type == ROOK) ? 4 : 0;
        int dcount = (type == QUEEN) ? 8 : 4;
        for (int d = dstart; d < dstart + dcount; ++d) {
            int rr = rank + DR[d];
            int ff = file + DF[d];
            while (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) {
                int t = rr * 8 + ff;
                int target = p.board[t];
                if (target == 0) {
                    moves.push_back(mkMove(sq, t, 0, 0));
                } else {
                    if (pieceColor(target) != us) moves.push_back(mkMove(sq, t, 0, 0));
                    break;
                }
                rr += DR[d];
                ff += DF[d];
            }
        }
    }
}

inline void generateLegalMoves(const Position& p, std::vector<Move>& out) {
    std::vector<Move> pseudo;
    pseudo.reserve(64);
    generatePseudoMoves(p, pseudo);
    out.clear();
    out.reserve(pseudo.size());
    int us = p.side;
    int them = us ^ 1;
    for (const Move& m : pseudo) {
        Position child = makeMove(p, m);
        if (!isSquareAttacked(child, child.kingSq[us], them)) {
            out.push_back(m);
        }
    }
}

inline int evaluateClassical(const Position& p) {
    int score = 0;
    int phase = 0;
    int bishops[2] = {0, 0};

    for (int sq = 0; sq < 64; ++sq) {
        int pc = p.board[sq];
        if (pc == 0) continue;
        int c = pieceColor(pc);
        int t = pieceType(pc);
        int idx = (c == WHITE) ? sq : (sq ^ 56);
        int sign = (c == WHITE) ? 1 : -1;
        int val = PIECE_VALUE[t];
        switch (t) {
            case PAWN:
                val += PAWN_PST[idx];
                break;
            case KNIGHT:
                val += KNIGHT_PST[idx];
                phase += 1;
                break;
            case BISHOP:
                val += BISHOP_PST[idx];
                phase += 1;
                ++bishops[c];
                break;
            case ROOK:
                val += ROOK_PST[idx];
                phase += 2;
                break;
            case QUEEN:
                val += QUEEN_PST[idx];
                phase += 4;
                break;
            default:
                break;
        }
        score += sign * val;
    }

    if (bishops[WHITE] >= 2) score += 30;
    if (bishops[BLACK] >= 2) score -= 30;

    for (int c = 0; c < 2; ++c) {
        int ksq = p.kingSq[c];
        if (ksq < 0) continue;
        int idx = (c == WHITE) ? ksq : (ksq ^ 56);
        int v = (phase <= 8) ? KING_END_PST[idx] : KING_MID_PST[idx];
        score += (c == WHITE) ? v : -v;
    }

    return (p.side == WHITE) ? score : -score;
}

inline int nnFeatureIndex(const Position& p, int sq, int pc) {
    int type = pieceType(pc);
    int color = pieceColor(pc);
    int s = (p.side == WHITE) ? sq : (sq ^ 56);
    int slot = (color == p.side) ? 0 : 1;
    return (slot * 6 + (type - 1)) * 64 + s;
}

#ifdef AETHER_NO_NN_HEADER
inline int nnEvaluate(const Position&) { return 0; }
inline int evaluate(const Position& p) { return evaluateClassical(p); }
#else
#include "aether_nn_weights.hpp"

inline int nnEvaluate(const Position& p) {
    using namespace aether_nn;
    float h1pre[H1];
    float h2pre[H2];
    float h1[H1];
    float h2[H2];

    for (int i = 0; i < H1; ++i) h1pre[i] = B1[i];
    for (int sq = 0; sq < 64; ++sq) {
        int pc = p.board[sq];
        if (pc == 0) continue;
        int f = nnFeatureIndex(p, sq, pc);
        const float* row = W1[f];
        for (int i = 0; i < H1; ++i) h1pre[i] += row[i];
    }
    for (int i = 0; i < H1; ++i) h1[i] = (h1pre[i] > 0.0f) ? h1pre[i] : 0.0f;

    for (int k = 0; k < H2; ++k) h2pre[k] = B2[k];
    for (int j = 0; j < H1; ++j) {
        float a = h1[j];
        if (a == 0.0f) continue;
        const float* row = W2[j];
        for (int k = 0; k < H2; ++k) h2pre[k] += row[k] * a;
    }
    for (int k = 0; k < H2; ++k) h2[k] = (h2pre[k] > 0.0f) ? h2pre[k] : 0.0f;

    float out = B3;
    for (int k = 0; k < H2; ++k) out += W3[k] * h2[k];

    float cp = out * 100.0f;
    int v = static_cast<int>(cp + (cp >= 0.0f ? 0.5f : -0.5f));
    if (v > 15000) v = 15000;
    if (v < -15000) v = -15000;
    (void)h1pre;
    (void)h2pre;
    return v;
}

inline int evaluate(const Position& p) {
    return nnEvaluate(p);
}
#endif

struct SearchContext {
    std::vector<TTEntry> tt;
    std::vector<uint64_t> path;
    Move killers[MAX_PLY][2];
    int history[2][64][64];
    uint64_t nodes = 0;
    std::atomic<uint64_t> liveNodes{0};
    std::atomic<bool> stop{false};
    std::chrono::steady_clock::time_point start;
    long long timeLimitMs = 0;

    SearchContext() : tt(TT_SIZE) {
        std::memset(killers, 0, sizeof(killers));
        std::memset(history, 0, sizeof(history));
    }

    bool stopped() const {
        return stop.load(std::memory_order_relaxed);
    }

    bool timeUp() const {
        if (timeLimitMs <= 0) return false;
        auto now = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count();
        return elapsed >= timeLimitMs;
    }

    void resetSearch() {
        nodes = 0;
        liveNodes.store(0, std::memory_order_relaxed);
        stop.store(false, std::memory_order_relaxed);
        path.clear();
        std::memset(killers, 0, sizeof(killers));
        std::memset(history, 0, sizeof(history));
    }
};

inline bool isQuietMove(const Position& p, const Move& m) {
    if (m.flags & FLAG_EP) return false;
    if (m.promo != 0) return false;
    return p.board[m.to] == 0;
}

inline int scoreMove(const Position& p, const Move& m, const SearchContext& ctx,
                     int ply, const Move& ttMove) {
    int score = 0;
    if (moveValid(ttMove) && sameMove(m, ttMove)) {
        score += 10000000;
    }

    int victim = 0;
    if (m.flags & FLAG_EP) {
        victim = PAWN;
    } else {
        int target = p.board[m.to];
        if (target != 0) victim = pieceType(target);
    }

    if (victim != 0) {
        int attacker = pieceType(p.board[m.from]);
        score += 1000000 + PIECE_VALUE[victim] * 10 - PIECE_VALUE[attacker];
    }
    if (m.promo != 0) {
        score += 900000 + PIECE_VALUE[m.promo];
    }

    if (victim == 0 && m.promo == 0 && ply < MAX_PLY) {
        if (sameMove(m, ctx.killers[ply][0])) {
            score += 800000;
        } else if (sameMove(m, ctx.killers[ply][1])) {
            score += 700000;
        } else {
            score += ctx.history[p.side][m.from][m.to];
        }
    }
    return score;
}

inline int quiescence(const Position& pos, int alpha, int beta, int ply, SearchContext& ctx) {
    if (ctx.stopped()) return 0;
    ctx.nodes++;
    if ((ctx.nodes & 2047ULL) == 0) {
        ctx.liveNodes.store(ctx.nodes, std::memory_order_relaxed);
        if (ctx.timeUp()) {
            ctx.stop.store(true, std::memory_order_relaxed);
            return 0;
        }
    }
    if (pos.halfmove >= 100) return 0;
    if (ply >= MAX_PLY - 1) return evaluate(pos);

    bool checked = inCheck(pos);

    if (!checked) {
        int stand = evaluate(pos);
        if (stand >= beta) return stand;
        if (stand > alpha) alpha = stand;
    }

    std::vector<Move> moves;
    generateLegalMoves(pos, moves);
    if (moves.empty()) {
        return checked ? (-MATE + ply) : alpha;
    }

    struct Scored {
        int score;
        Move m;
    };
    std::vector<Scored> caps;
    caps.reserve(moves.size());
    for (const Move& m : moves) {
        int victim = 0;
        if (m.flags & FLAG_EP) {
            victim = PAWN;
        } else {
            int target = pos.board[m.to];
            if (target != 0) victim = pieceType(target);
        }
        if (!checked && victim == 0 && m.promo == 0) continue;
        int attacker = pieceType(pos.board[m.from]);
        int sc = 0;
        if (victim != 0) sc += PIECE_VALUE[victim] * 10 - PIECE_VALUE[attacker];
        if (m.promo != 0) sc += PIECE_VALUE[m.promo];
        caps.push_back({sc, m});
    }

    std::sort(caps.begin(), caps.end(), [](const Scored& a, const Scored& b) {
        return a.score > b.score;
    });

    for (const Scored& s : caps) {
        Position child = makeMove(pos, s.m);
        ctx.path.push_back(child.hash);
        int score = -quiescence(child, -beta, -alpha, ply + 1, ctx);
        ctx.path.pop_back();
        if (ctx.stopped()) return 0;
        if (score >= beta) return score;
        if (score > alpha) alpha = score;
    }
    return alpha;
}

inline int alphabeta(const Position& pos, int depth, int alpha, int beta,
                     int ply, SearchContext& ctx) {
    if (ctx.stopped()) return 0;

    if (depth <= 0) {
        return quiescence(pos, alpha, beta, ply, ctx);
    }

    ctx.nodes++;
    if ((ctx.nodes & 2047ULL) == 0) {
        ctx.liveNodes.store(ctx.nodes, std::memory_order_relaxed);
        if (ctx.timeUp()) {
            ctx.stop.store(true, std::memory_order_relaxed);
            return 0;
        }
    }

    if (ply > 0) {
        int seen = 0;
        for (uint64_t h : ctx.path) {
            if (h == pos.hash) {
                ++seen;
                if (seen >= 2) return 0;
            }
        }
    }
    if (pos.halfmove >= 100) return 0;
    if (ply >= MAX_PLY - 1) return evaluate(pos);

    int alphaOrig = alpha;
    size_t ttIndex = static_cast<size_t>(pos.hash & static_cast<uint64_t>(TT_SIZE - 1));
    TTEntry& entry = ctx.tt[ttIndex];
    Move ttMove{};
    if (entry.flag != TT_NONE && entry.key == pos.hash) {
        ttMove = entry.best;
        if (entry.depth >= depth) {
            int s = entry.score;
            if (s > MATE_IN_MAX) s -= ply;
            else if (s < -MATE_IN_MAX) s += ply;
            if (entry.flag == TT_EXACT) return s;
            if (entry.flag == TT_LOWER) {
                if (s > alpha) alpha = s;
            } else if (entry.flag == TT_UPPER) {
                if (s < beta) beta = s;
            }
            if (alpha >= beta) return s;
        }
    }

    int us = pos.side;
    bool checked = inCheck(pos);

    if (!checked && depth >= 3 && beta < MATE_IN_MAX && hasNonPawnMaterial(pos, us)) {
        int staticEval = evaluate(pos);
        if (staticEval >= beta) {
            Position nullPos = makeNullMove(pos);
            ctx.path.push_back(nullPos.hash);
            int nullScore = -alphabeta(nullPos, depth - 3, -beta, -beta + 1, ply + 1, ctx);
            ctx.path.pop_back();
            if (ctx.stopped()) return 0;
            if (nullScore >= beta) return beta;
        }
    }

    std::vector<Move> moves;
    generateLegalMoves(pos, moves);
    if (moves.empty()) {
        return checked ? (-MATE + ply) : 0;
    }

    struct Scored {
        int score;
        Move m;
    };
    std::vector<Scored> scored;
    scored.reserve(moves.size());
    for (const Move& m : moves) {
        scored.push_back({scoreMove(pos, m, ctx, ply, ttMove), m});
    }
    std::sort(scored.begin(), scored.end(), [](const Scored& a, const Scored& b) {
        return a.score > b.score;
    });

    int bestScore = -INF;
    Move bestMove{};
    for (const Scored& s : scored) {
        Position child = makeMove(pos, s.m);
        ctx.path.push_back(child.hash);
        int score = -alphabeta(child, depth - 1, -beta, -alpha, ply + 1, ctx);
        ctx.path.pop_back();
        if (ctx.stopped()) return 0;

        if (score > bestScore) {
            bestScore = score;
            bestMove = s.m;
        }
        if (score > alpha) {
            alpha = score;
            if (alpha >= beta) {
                if (isQuietMove(pos, s.m) && ply < MAX_PLY) {
                    if (!sameMove(ctx.killers[ply][0], s.m)) {
                        ctx.killers[ply][1] = ctx.killers[ply][0];
                        ctx.killers[ply][0] = s.m;
                    }
                    int& h = ctx.history[us][s.m.from][s.m.to];
                    h += depth * depth;
                    if (h > 1000000) h /= 2;
                }
                break;
            }
        }
    }

    uint8_t flag = TT_EXACT;
    if (bestScore <= alphaOrig) flag = TT_UPPER;
    else if (bestScore >= beta) flag = TT_LOWER;

    int storeScore = bestScore;
    if (storeScore > MATE_IN_MAX) storeScore += ply;
    else if (storeScore < -MATE_IN_MAX) storeScore -= ply;

    if (entry.key != pos.hash || depth >= entry.depth) {
        entry.key = pos.hash;
        entry.best = bestMove;
        entry.score = static_cast<int16_t>(storeScore);
        entry.depth = static_cast<int16_t>(depth);
        entry.flag = flag;
    }
    return bestScore;
}

inline int searchRoot(const Position& pos, int depth, SearchContext& ctx, Move& bestOut) {
    bestOut = Move{};
    Move ttMove{};
    size_t ttIndex = static_cast<size_t>(pos.hash & static_cast<uint64_t>(TT_SIZE - 1));
    TTEntry& entry = ctx.tt[ttIndex];
    if (entry.flag != TT_NONE && entry.key == pos.hash) {
        ttMove = entry.best;
    }

    std::vector<Move> moves;
    generateLegalMoves(pos, moves);
    if (moves.empty()) return 0;

    struct Scored {
        int score;
        Move m;
    };
    std::vector<Scored> scored;
    scored.reserve(moves.size());
    for (const Move& m : moves) {
        scored.push_back({scoreMove(pos, m, ctx, 0, ttMove), m});
    }
    std::sort(scored.begin(), scored.end(), [](const Scored& a, const Scored& b) {
        return a.score > b.score;
    });

    int alpha = -INF;
    int bestScore = -INF;
    Move bestMove{};
    for (const Scored& s : scored) {
        Position child = makeMove(pos, s.m);
        ctx.path.push_back(child.hash);
        int score = -alphabeta(child, depth - 1, -INF, -alpha, 1, ctx);
        ctx.path.pop_back();
        if (ctx.stopped()) break;
        if (score > bestScore) {
            bestScore = score;
            bestMove = s.m;
        }
        if (score > alpha) alpha = score;
    }

    if (!ctx.stopped() && moveValid(bestMove)) {
        bestOut = bestMove;
        if (entry.key != pos.hash || depth >= entry.depth) {
            entry.key = pos.hash;
            entry.best = bestMove;
            entry.score = static_cast<int16_t>(bestScore);
            entry.depth = static_cast<int16_t>(depth);
            entry.flag = TT_EXACT;
        }
    }
    return bestScore;
}

inline std::string moveToUCI(const Move& m) {
    std::string s;
    s += static_cast<char>('a' + (m.from & 7));
    s += static_cast<char>('1' + (m.from >> 3));
    s += static_cast<char>('a' + (m.to & 7));
    s += static_cast<char>('1' + (m.to >> 3));
    if (m.promo != 0) {
        char pc = 'q';
        switch (m.promo) {
            case KNIGHT: pc = 'n'; break;
            case BISHOP: pc = 'b'; break;
            case ROOK: pc = 'r'; break;
            default: pc = 'q'; break;
        }
        s += pc;
    }
    return s;
}

inline bool applyUCIMove(Position& p, const std::string& uci) {
    if (uci.size() < 4) return false;
    if (uci[0] < 'a' || uci[0] > 'h' || uci[1] < '1' || uci[1] > '8') return false;
    if (uci[2] < 'a' || uci[2] > 'h' || uci[3] < '1' || uci[3] > '8') return false;

    int from = (uci[1] - '1') * 8 + (uci[0] - 'a');
    int to = (uci[3] - '1') * 8 + (uci[2] - 'a');
    int promo = 0;
    if (uci.size() >= 5) {
        switch (uci[4]) {
            case 'q': promo = QUEEN; break;
            case 'r': promo = ROOK; break;
            case 'b': promo = BISHOP; break;
            case 'n': promo = KNIGHT; break;
            default: return false;
        }
    }

    std::vector<Move> legal;
    generateLegalMoves(p, legal);
    for (const Move& m : legal) {
        if (m.from == from && m.to == to) {
            if (promo == 0) {
                if (m.promo == 0 || m.promo == QUEEN) {
                    p = makeMove(p, m);
                    return true;
                }
            } else if (m.promo == promo) {
                p = makeMove(p, m);
                return true;
            }
        }
    }
    return false;
}

inline std::vector<Move> extractPV(const Position& root, const SearchContext& ctx, int maxLen = 16) {
    std::vector<Move> pv;
    Position pos = root;
    for (int i = 0; i < maxLen; ++i) {
        size_t idx = static_cast<size_t>(pos.hash & static_cast<uint64_t>(TT_SIZE - 1));
        const TTEntry& e = ctx.tt[idx];
        if (e.flag == TT_NONE || e.key != pos.hash || !moveValid(e.best)) break;
        std::vector<Move> legal;
        generateLegalMoves(pos, legal);
        bool found = false;
        Move chosen{};
        for (const Move& m : legal) {
            if (sameMove(m, e.best)) {
                chosen = m;
                found = true;
                break;
            }
        }
        if (!found) break;
        pv.push_back(chosen);
        pos = makeMove(pos, chosen);
        if (pos.halfmove >= 100) break;
    }
    return pv;
}

inline std::string pvToUCI(const std::vector<Move>& pv) {
    std::string s;
    for (size_t i = 0; i < pv.size(); ++i) {
        if (i) s += ' ';
        s += moveToUCI(pv[i]);
    }
    return s;
}

inline uint64_t perft(const Position& pos, int depth) {
    if (depth <= 0) return 1;
    std::vector<Move> moves;
    generateLegalMoves(pos, moves);
    if (depth == 1) return static_cast<uint64_t>(moves.size());
    uint64_t nodes = 0;
    for (const Move& m : moves) {
        Position child = makeMove(pos, m);
        nodes += perft(child, depth - 1);
    }
    return nodes;
}

// True when the side to move has no legal move and is checkmated.
inline bool isCheckmate(const Position& p) {
    std::vector<Move> moves;
    generateLegalMoves(p, moves);
    return moves.empty() && inCheck(p);
}

inline bool isStalemate(const Position& p) {
    std::vector<Move> moves;
    generateLegalMoves(p, moves);
    return moves.empty() && !inCheck(p);
}

} // namespace aether
