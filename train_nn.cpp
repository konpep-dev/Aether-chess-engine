// Aether 1.0 Flash — AetherNet trainer (distils classical eval into an MLP).
// Architecture: 768 -> 128 (ReLU) -> 64 (ReLU) -> 1  (score in pawns)
// Training: Adam, cosine LR, L2, best-validation checkpoint restore.
// Build: g++ -O3 -std=c++17 -Wall -Wextra -o train_nn.exe train_nn.cpp
// Run:   .\train_nn.exe [games] [maxPlies] [epochs]
//        writes aether_nn_weights.hpp, CSVs, plots\*.png and aether_report.html

#define AETHER_NO_NN_HEADER
#include "aether_core.hpp"

#include <climits>
#include <fstream>
#include <limits>
#include <thread>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <filesystem>

using namespace aether;

namespace {

constexpr int FEATURES = 768;
constexpr int H1 = 128;
constexpr int H2 = 64;

float W1[FEATURES][H1];
float B1[H1];
float W2[H1][H2];
float B2[H2];
float W3[H2];
float B3;

float gW1[FEATURES][H1];
float gB1[H1];
float gW2[H1][H2];
float gB2[H2];
float gW3[H2];
float gB3;

float mW1[FEATURES][H1], vW1[FEATURES][H1];
float mB1[H1], vB1[H1];
float mW2[H1][H2], vW2[H1][H2];
float mB2[H2], vB2[H2];
float mW3[H2], vW3[H2];
float mB3, vB3;

struct Sample {
    Position pos;
    float target;
};

std::mt19937_64 g_rng(0xC0FFEE1234ULL);

float randn() {
    static bool has = false;
    static float spare = 0.0f;
    if (has) {
        has = false;
        return spare;
    }
    float u1, u2, s;
    do {
        u1 = static_cast<float>((g_rng() >> 11) * (1.0 / 9007199254740992.0));
        u2 = static_cast<float>((g_rng() >> 11) * (1.0 / 9007199254740992.0));
        u1 = u1 * 2.0f - 1.0f;
        u2 = u2 * 2.0f - 1.0f;
        s = u1 * u1 + u2 * u2;
    } while (s >= 1.0f || s == 0.0f);
    s = std::sqrt(-2.0f * std::log(s) / s);
    spare = u2 * s;
    has = true;
    return u1 * s;
}

int collectFeatures(const Position& p, int* feats) {
    int n = 0;
    for (int sq = 0; sq < 64; ++sq) {
        int pc = p.board[sq];
        if (pc == 0) continue;
        feats[n++] = nnFeatureIndex(p, sq, pc);
    }
    return n;
}

float forward(const Position& p) {
    int feats[64];
    int nf = collectFeatures(p, feats);

    float h1pre[H1];
    float h1[H1];
    for (int j = 0; j < H1; ++j) h1pre[j] = B1[j];
    for (int t = 0; t < nf; ++t) {
        const float* row = W1[feats[t]];
        for (int j = 0; j < H1; ++j) h1pre[j] += row[j];
    }
    for (int j = 0; j < H1; ++j) h1[j] = (h1pre[j] > 0.0f) ? h1pre[j] : 0.0f;

    float h2pre[H2];
    float h2p[H2];
    for (int k = 0; k < H2; ++k) h2pre[k] = B2[k];
    for (int j = 0; j < H1; ++j) {
        float a = h1[j];
        if (a == 0.0f) continue;
        const float* row = W2[j];
        for (int k = 0; k < H2; ++k) h2pre[k] += row[k] * a;
    }
    for (int k = 0; k < H2; ++k) h2p[k] = (h2pre[k] > 0.0f) ? h2pre[k] : 0.0f;

    float out = B3;
    for (int k = 0; k < H2; ++k) out += W3[k] * h2p[k];
    return out;
}

void zeroGrads() {
    std::memset(gW1, 0, sizeof(gW1));
    std::memset(gB1, 0, sizeof(gB1));
    std::memset(gW2, 0, sizeof(gW2));
    std::memset(gB2, 0, sizeof(gB2));
    std::memset(gW3, 0, sizeof(gW3));
    gB3 = 0.0f;
}

float backwardTo(const Position& p, float target,
                 float* gW1, float* gB1, float* gW2, float* gB2,
                 float* gW3, float* gB3) {
    int feats[64];
    int nf = collectFeatures(p, feats);

    float h1pre[H1];
    float h1[H1];
    for (int j = 0; j < H1; ++j) h1pre[j] = B1[j];
    for (int t = 0; t < nf; ++t) {
        const float* row = W1[feats[t]];
        for (int j = 0; j < H1; ++j) h1pre[j] += row[j];
    }
    for (int j = 0; j < H1; ++j) h1[j] = (h1pre[j] > 0.0f) ? h1pre[j] : 0.0f;

    float h2pre[H2];
    float h2p[H2];
    for (int k = 0; k < H2; ++k) h2pre[k] = B2[k];
    for (int j = 0; j < H1; ++j) {
        float a = h1[j];
        if (a == 0.0f) continue;
        const float* row = W2[j];
        for (int k = 0; k < H2; ++k) h2pre[k] += row[k] * a;
    }
    for (int k = 0; k < H2; ++k) h2p[k] = (h2pre[k] > 0.0f) ? h2pre[k] : 0.0f;

    float out = B3;
    for (int k = 0; k < H2; ++k) out += W3[k] * h2p[k];

    float diff = out - target; // dL/dout for L = 0.5*(out-target)^2

    float dh2[H2];
    for (int k = 0; k < H2; ++k) {
        gW3[k] += diff * h2p[k];
        dh2[k] = (h2pre[k] > 0.0f) ? (W3[k] * diff) : 0.0f;
        gB2[k] += dh2[k];
    }
    gB3[0] += diff;

    float dh1[H1];
    for (int j = 0; j < H1; ++j) {
        if (h1pre[j] <= 0.0f) {
            dh1[j] = 0.0f;
            continue;
        }
        float sum = 0.0f;
        const float* row = W2[j];
        for (int k = 0; k < H2; ++k) sum += row[k] * dh2[k];
        dh1[j] = sum;
        gB1[j] += sum;
    }

    for (int j = 0; j < H1; ++j) {
        if (h1[j] == 0.0f) continue;
        for (int k = 0; k < H2; ++k) {
            gW2[j * H2 + k] += h1[j] * dh2[k];
        }
    }

    for (int t = 0; t < nf; ++t) {
        float* grows = gW1 + feats[t] * H1;
        for (int j = 0; j < H1; ++j) grows[j] += dh1[j];
    }
    return diff;
}

void adamStep(float* w, const float* g, float* m, float* v, size_t n,
              float lr, float beta1, float beta2, float bc1, float bc2) {
    const float eps = 1e-8f;
    const float omb1 = 1.0f - beta1;
    const float omb2 = 1.0f - beta2;
    for (size_t i = 0; i < n; ++i) {
        float gi = g[i];
        float mi = beta1 * m[i] + omb1 * gi;
        float vi = beta2 * v[i] + omb2 * gi * gi;
        m[i] = mi;
        v[i] = vi;
        float mhat = mi / bc1;
        float vhat = vi / bc2;
        w[i] -= lr * mhat / (std::sqrt(vhat) + eps);
    }
}

void exportWeights(const char* path) {
    std::ofstream ofs(path);
    if (!ofs) {
        std::cerr << "cannot write " << path << "\n";
        std::exit(1);
    }
    ofs << "// Auto-generated by train_nn.cpp — AetherNet MLP weights.\n";
    ofs << "// 768 inputs (side-to-move perspective, 12 piece types x 64 squares)\n";
    ofs << "// -> 128 ReLU -> 64 ReLU -> 1 output in pawns. Evaluation multiplies by 100.\n";
    ofs << "#pragma once\n\nnamespace aether_nn {\n";
    ofs << "inline constexpr int FEATURES = " << FEATURES << ";\n";
    ofs << "inline constexpr int H1 = " << H1 << ";\n";
    ofs << "inline constexpr int H2 = " << H2 << ";\n\n";
    ofs << std::setprecision(8);

    ofs << "inline const float W1[FEATURES][H1] = {\n";
    for (int f = 0; f < FEATURES; ++f) {
        ofs << "  {";
        for (int j = 0; j < H1; ++j) {
            if (j) ofs << ',';
            ofs << W1[f][j] << 'f';
        }
        ofs << "}" << (f + 1 < FEATURES ? "," : "") << "\n";
    }
    ofs << "};\n\n";

    ofs << "inline const float B1[H1] = {";
    for (int j = 0; j < H1; ++j) {
        if (j) ofs << ',';
        ofs << B1[j] << 'f';
    }
    ofs << "};\n\n";

    ofs << "inline const float W2[H1][H2] = {\n";
    for (int j = 0; j < H1; ++j) {
        ofs << "  {";
        for (int k = 0; k < H2; ++k) {
            if (k) ofs << ',';
            ofs << W2[j][k] << 'f';
        }
        ofs << "}" << (j + 1 < H1 ? "," : "") << "\n";
    }
    ofs << "};\n\n";

    ofs << "inline const float B2[H2] = {";
    for (int k = 0; k < H2; ++k) {
        if (k) ofs << ',';
        ofs << B2[k] << 'f';
    }
    ofs << "};\n\n";

    ofs << "inline const float W3[H2] = {";
    for (int k = 0; k < H2; ++k) {
        if (k) ofs << ',';
        ofs << W3[k] << 'f';
    }
    ofs << "};\n\n";

    ofs << "inline const float B3 = " << B3 << "f;\n";
    ofs << "} // namespace aether_nn\n";
    ofs.close();
    std::cout << "wrote " << path << "\n";
}

void exportTrainingArtifacts(const std::vector<Sample>& val) {
    {
        std::ofstream ofs("training_weights.csv");
        ofs << "layer,index,value\n";
        ofs << std::setprecision(9);
        long idx = 0;
        for (int f = 0; f < FEATURES; ++f) {
            for (int j = 0; j < H1; ++j) ofs << "W1," << idx++ << "," << W1[f][j] << "\n";
        }
        idx = 0;
        for (int j = 0; j < H1; ++j) ofs << "B1," << idx++ << "," << B1[j] << "\n";
        idx = 0;
        for (int j = 0; j < H1; ++j) {
            for (int k = 0; k < H2; ++k) ofs << "W2," << idx++ << "," << W2[j][k] << "\n";
        }
        idx = 0;
        for (int k = 0; k < H2; ++k) ofs << "B2," << idx++ << "," << B2[k] << "\n";
        idx = 0;
        for (int k = 0; k < H2; ++k) ofs << "W3," << idx++ << "," << W3[k] << "\n";
        ofs << "B3,0," << B3 << "\n";
    }
    {
        std::ofstream ofs("training_predictions.csv");
        ofs << "split,target_cp,pred_cp\n";
        ofs << std::fixed << std::setprecision(3);
        for (const Sample& s : val) {
            float pred = forward(s.pos);
            ofs << "val," << static_cast<double>(s.target) * 100.0 << ","
                << static_cast<double>(pred) * 100.0 << "\n";
        }
    }
}

std::vector<Sample> loadLabeledDataset(const std::string& path) {
    std::vector<Sample> samples;
    std::ifstream f(path);
    if (!f) return samples;

    std::string line;
    std::getline(f, line); // skip header

    while (std::getline(f, line)) {
        if (line.empty()) continue;

        std::string fenStr, sideStr, labelStr, sourceStr;

        if (!line.empty() && line[0] == '"') {
            size_t endQuote = line.find('"', 1);
            if (endQuote == std::string::npos) continue;
            fenStr = line.substr(1, endQuote - 1);
            size_t restStart = line.find(',', endQuote + 1);
            if (restStart == std::string::npos) continue;
            std::string rest = line.substr(restStart + 1);
            std::stringstream rs(rest);
            std::getline(rs, sideStr, ',');
            std::getline(rs, labelStr, ',');
            std::getline(rs, sourceStr);
        } else {
            std::stringstream ss(line);
            std::getline(ss, fenStr, ',');
            std::getline(ss, sideStr, ',');
            std::getline(ss, labelStr, ',');
            std::getline(ss, sourceStr);
        }

        if (fenStr.empty() || labelStr.empty()) continue;

        try {
            Position p = parseFEN(fenStr);
            float labelCp = std::stof(labelStr);
            Sample s;
            s.pos = p;
            s.target = labelCp / 100.0f; // centipawns -> pawns
            samples.push_back(s);
        } catch (...) {
            continue;
        }
    }

    std::cout << "loaded " << samples.size() << " labeled positions from " << path << "\n";
    return samples;
}

std::vector<Sample> makeDataset(int games, int maxPlies) {
    std::vector<Sample> samples;
    samples.reserve(static_cast<size_t>(games) * 60);

    for (int g = 0; g < games; ++g) {
        Position pos = startPosition();
        for (int ply = 0; ply < maxPlies; ++ply) {
            std::vector<Move> moves;
            generateLegalMoves(pos, moves);
            if (moves.empty()) break;

            if (ply >= 2) {
                Sample s;
                s.pos = pos;
                s.target = static_cast<float>(evaluateClassical(pos)) / 100.0f;
                samples.push_back(s);
            }

            Move chosen = moves[g_rng() % moves.size()];
            bool randomMove = (ply < 6) || ((g_rng() % 100) < 35);
            if (!randomMove) {
                int bestScore = INT_MAX;
                std::vector<Move> bests;
                for (const Move& m : moves) {
                    Position child = makeMove(pos, m);
                    int sc = evaluateClassical(child);
                    if (sc < bestScore) {
                        bestScore = sc;
                        bests.clear();
                        bests.push_back(m);
                    } else if (sc == bestScore) {
                        bests.push_back(m);
                    }
                }
                chosen = bests[g_rng() % bests.size()];
            }
            pos = makeMove(pos, chosen);
            if (pos.halfmove >= 100) break;
        }
    }
    return samples;
}

} // namespace

int main(int argc, char** argv) {
    initAether();
    std::cout << std::unitbuf;

    int games = 8000;
    int maxPlies = 120;
    int epochs = 24;
    int batchSize = 64;
    float lr0 = 0.003f;
    float lrMin = 0.0001f;
    float weightDecay = 1e-4f;
    int threads = std::thread::hardware_concurrency();
    if (threads < 1) threads = 1;
    if (threads > 32) threads = 32;
    bool gamesSet = false, pliesSet = false, epochsSet = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char* name) -> int {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << name << "\n";
                std::exit(1);
            }
            return std::atoi(argv[++i]);
        };
        if (a == "--games") games = next("--games");
        else if (a == "--plies") maxPlies = next("--plies");
        else if (a == "--epochs") epochs = next("--epochs");
        else if (a == "--batch") batchSize = next("--batch");
        else if (a == "--threads") threads = next("--threads");
        else if (a == "--lr") lr0 = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--lr-min") lrMin = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--wd") weightDecay = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--help") {
            std::cout << "Usage: train_nn.exe [--games N] [--plies N] [--epochs N]\n"
                         "         [--batch N] [--threads N] [--lr X] [--lr-min X] [--wd X]\n"
                         "Positional: games plies epochs\n";
            return 0;
        } else {
            if (!gamesSet) { games = std::atoi(a.c_str()); gamesSet = true; }
            else if (!pliesSet) { maxPlies = std::atoi(a.c_str()); pliesSet = true; }
            else if (!epochsSet) { epochs = std::atoi(a.c_str()); epochsSet = true; }
        }
    }
    bool useLabeled = std::filesystem::exists("data/search_labeled.csv");
    std::vector<Sample> all;
    auto t0 = std::chrono::steady_clock::now();
    if (useLabeled) {
        all = loadLabeledDataset("data/search_labeled.csv");
        std::cout << "using search-based labels from data/search_labeled.csv\n";
    } else {
        std::cout << "generating dataset from " << games << " games...\n";
        all = makeDataset(games, maxPlies);
    }
    auto t1 = std::chrono::steady_clock::now();
    std::cout << "samples: " << all.size() << " ("
              << std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count()
              << " ms)\n";

    if (all.size() < 200) {
        std::cerr << "not enough samples\n";
        return 1;
    }

    std::shuffle(all.begin(), all.end(), g_rng);
    size_t valCount = all.size() / 20;
    std::vector<Sample> val(all.end() - static_cast<long>(valCount), all.end());
    all.resize(all.size() - valCount);

    // Init weights small.
    auto initArray = [](float* a, size_t n, float stddev) {
        for (size_t i = 0; i < n; ++i) a[i] = randn() * stddev;
    };
    initArray(&W1[0][0], static_cast<size_t>(FEATURES) * H1, 0.05f);
    initArray(B1, H1, 0.0f);
    initArray(&W2[0][0], static_cast<size_t>(H1) * H2, 0.10f);
    initArray(B2, H2, 0.0f);
    initArray(W3, H2, 0.05f);
    B3 = 0.0f;
    std::memset(mW1, 0, sizeof(mW1)); std::memset(vW1, 0, sizeof(vW1));
    std::memset(mB1, 0, sizeof(mB1)); std::memset(vB1, 0, sizeof(vB1));
    std::memset(mW2, 0, sizeof(mW2)); std::memset(vW2, 0, sizeof(vW2));
    std::memset(mB2, 0, sizeof(mB2)); std::memset(vB2, 0, sizeof(vB2));
    std::memset(mW3, 0, sizeof(mW3)); std::memset(vW3, 0, sizeof(vW3));
    mB3 = 0.0f; vB3 = 0.0f;

    const float beta1 = 0.9f;
    const float beta2 = 0.999f;
    long long step = 0;

    std::vector<float> bestW1(FEATURES * H1);
    std::vector<float> bestW2(H1 * H2);
    std::vector<float> bestW3(H2);
    std::memcpy(bestW1.data(), &W1[0][0], sizeof(bestW1));
    std::memcpy(bestW2.data(), &W2[0][0], sizeof(bestW2));
    std::memcpy(bestW3.data(), W3, sizeof(bestW3));
    double bestValRmse = std::numeric_limits<double>::infinity();
    int bestEpoch = 0;

    std::ofstream log("training_log.csv");
    log << "epoch,lr,train_rmse_cp,train_mae_cp,val_rmse_cp,val_mae_cp,batches,samples_train,samples_val,seconds\n";

    double lastValMae = 0.0;
    double lastTrainRmse = 0.0;
    double lastTrainMae = 0.0;

    const size_t W1_FLAT = static_cast<size_t>(FEATURES) * H1;
    const size_t W2_FLAT = static_cast<size_t>(H1) * H2;
    const size_t W3_FLAT = static_cast<size_t>(H2);
    const size_t GRAD_SIZE = W1_FLAT + W2_FLAT + W3_FLAT +
                            static_cast<size_t>(H1) + static_cast<size_t>(H2) + 1;
    std::vector<std::vector<float>> threadGrads(
        static_cast<size_t>(threads), std::vector<float>(GRAD_SIZE, 0.0f));

    auto processRange = [&](size_t start, size_t end, float lr,
                           double& trainSE, double& trainAE, long long& trainN,
                           size_t& batchCount) {
        int nt = std::min<int>(threads, static_cast<int>(end - start));
        if (nt < 1) return;
        for (auto& tg : threadGrads) std::fill(tg.begin(), tg.end(), 0.0f);
        std::vector<float> batchDiff(end - start);
        auto computeBatch = [&](int t, size_t lo, size_t hi) {
            float* gw1 = threadGrads[t].data();
            float* gwb1 = gw1 + W1_FLAT;
            float* gw2 = gwb1 + H1;
            float* gwb2 = gw2 + W2_FLAT;
            float* gw3 = gwb2 + H2;
            float* gwb3 = gw3 + W3_FLAT;
            for (size_t i = lo; i < hi; ++i) {
                batchDiff[i - start] = backwardTo(all[i].pos, all[i].target,
                                                  gw1, gwb1, gw2, gwb2, gw3, gwb3);
            }
        };

        if (nt == 1) {
            computeBatch(0, start, end);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(nt));
            for (int t = 0; t < nt; ++t) {
                size_t lo = start + (end - start) * static_cast<size_t>(t) / nt;
                size_t hi = start + (end - start) * static_cast<size_t>(t + 1) / nt;
                pool.emplace_back(computeBatch, t, lo, hi);
            }
            for (auto& th : pool) th.join();
        }

        float* gw1 = &gW1[0][0];
        float* gw2 = &gW2[0][0];
        for (int t = 0; t < nt; ++t) {
            const float* tg = threadGrads[t].data();
            const float* gb1 = tg + W1_FLAT;
            const float* gw2t = tg + W1_FLAT + static_cast<size_t>(H1);
            const float* gb2 = tg + W1_FLAT + static_cast<size_t>(H1) + W2_FLAT;
            const float* gw3t = tg + W1_FLAT + static_cast<size_t>(H1) + W2_FLAT + static_cast<size_t>(H2);
            const float* gb3 = tg + W1_FLAT + static_cast<size_t>(H1) + W2_FLAT + static_cast<size_t>(H2) + W3_FLAT;
            for (size_t i = 0; i < W1_FLAT; ++i) gw1[i] += tg[i];
            for (size_t i = 0; i < W2_FLAT; ++i) gw2[i] += gw2t[i];
            for (size_t i = 0; i < W3_FLAT; ++i) gW3[i] += gw3t[i];
            for (int j = 0; j < H1; ++j) gB1[j] += gb1[j];
            for (int k = 0; k < H2; ++k) gB2[k] += gb2[k];
            gB3 += gb3[0];
        }

        float inv = 1.0f / static_cast<float>(end - start);
        for (size_t i = 0; i < W1_FLAT; ++i) gw1[i] *= inv;
        for (size_t i = 0; i < W2_FLAT; ++i) gw2[i] *= inv;
        for (size_t i = 0; i < W3_FLAT; ++i) gW3[i] *= inv;
        for (int j = 0; j < H1; ++j) gB1[j] *= inv;
        for (int k = 0; k < H2; ++k) gB2[k] *= inv;
        gB3 *= inv;

        for (size_t i = 0; i < W1_FLAT; ++i) gw1[i] += weightDecay * (&W1[0][0])[i];
        for (size_t i = 0; i < W2_FLAT; ++i) gw2[i] += weightDecay * (&W2[0][0])[i];
        for (size_t i = 0; i < W3_FLAT; ++i) gW3[i] += weightDecay * W3[i];

        ++step;
        float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));
        float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));
        adamStep(&W1[0][0], gw1, &mW1[0][0], &vW1[0][0], W1_FLAT, lr, beta1, beta2, bc1, bc2);
        adamStep(B1, gB1, mB1, vB1, H1, lr, beta1, beta2, bc1, bc2);
        adamStep(&W2[0][0], gw2, &mW2[0][0], &vW2[0][0], W2_FLAT, lr, beta1, beta2, bc1, bc2);
        adamStep(B2, gB2, mB2, vB2, H2, lr, beta1, beta2, bc1, bc2);
        adamStep(W3, gW3, mW3, vW3, H2, lr, beta1, beta2, bc1, bc2);
        adamStep(&B3, &gB3, &mB3, &vB3, 1, lr, beta1, beta2, bc1, bc2);

        zeroGrads();
        for (size_t i = 0; i < batchDiff.size(); ++i) {
            trainSE += static_cast<double>(batchDiff[i]) * static_cast<double>(batchDiff[i]);
            trainAE += std::fabs(static_cast<double>(batchDiff[i]));
        }
        trainN += static_cast<long long>(batchDiff.size());
        ++batchCount;
    };

    for (int epoch = 0; epoch < epochs; ++epoch) {
        std::shuffle(all.begin(), all.end(), g_rng);
        float lr = lrMin + 0.5f * (lr0 - lrMin) *
                   (1.0f + std::cos(3.14159265358979323846f * static_cast<float>(epoch) / epochs));
        size_t batchCount = 0;
        double trainSE = 0.0;
        double trainAE = 0.0;
        long long trainN = 0;

        for (size_t start = 0; start < all.size(); start += static_cast<size_t>(batchSize)) {
            size_t end = std::min(start + static_cast<size_t>(batchSize), all.size());
            processRange(start, end, lr, trainSE, trainAE, trainN, batchCount);
        }

        double valSE = 0.0;
        double valAE = 0.0;
        long long n = 0;
        for (const Sample& s : val) {
            float pred = forward(s.pos);
            double err = static_cast<double>(pred - s.target) * 100.0;
            valSE += err * err;
            valAE += std::fabs(err);
            ++n;
        }
        double valRmse = std::sqrt(valSE / static_cast<double>(n));
        double valMae = valAE / static_cast<double>(n);
        double trainRmse = std::sqrt(trainSE / static_cast<double>(trainN)) * 100.0;
        double trainMae = (trainAE / static_cast<double>(trainN)) * 100.0;

        lastTrainRmse = trainRmse;
        lastTrainMae = trainMae;
        lastValMae = valMae;

        if (valRmse < bestValRmse) {
            bestValRmse = valRmse;
            bestEpoch = epoch + 1;
            std::memcpy(bestW1.data(), &W1[0][0], sizeof(bestW1));
            std::memcpy(bestW2.data(), &W2[0][0], sizeof(bestW2));
            std::memcpy(bestW3.data(), W3, sizeof(bestW3));
        }

        auto now = std::chrono::steady_clock::now();
        double sec = std::chrono::duration_cast<std::chrono::milliseconds>(now - t1).count() / 1000.0;

        log << (epoch + 1) << ',' << std::fixed << std::setprecision(6) << lr << ','
            << std::setprecision(4) << trainRmse << ',' << trainMae << ','
            << valRmse << ',' << valMae << ',' << batchCount << ','
            << trainN << ',' << n << ',' << std::setprecision(3) << sec << "\n";
        log.flush();

        std::cout << "epoch " << (epoch + 1) << "/" << epochs
                  << " lr=" << std::fixed << std::setprecision(5) << lr
                  << " train_rmse_cp=" << std::setprecision(2) << trainRmse
                  << " val_rmse_cp=" << valRmse
                  << " val_mae_cp=" << valMae
                  << " batches=" << batchCount
                  << " elapsed=" << std::setprecision(1) << sec << "s\n";
    }

    log.close();

    // Restore the best validation model before exporting.
    std::memcpy(&W1[0][0], bestW1.data(), sizeof(bestW1));
    std::memcpy(&W2[0][0], bestW2.data(), sizeof(bestW2));
    std::memcpy(W3, bestW3.data(), sizeof(bestW3));
    std::cout << "restored best model from epoch " << bestEpoch
              << " (val_rmse_cp=" << std::fixed << std::setprecision(2) << bestValRmse << ")\n";

    exportWeights("aether_nn_weights.hpp");
    exportTrainingArtifacts(val);

    std::cout << std::fixed << std::setprecision(2)
              << "final: train_rmse_cp=" << lastTrainRmse
              << " train_mae_cp=" << lastTrainMae
              << " best_val_rmse_cp=" << bestValRmse
              << " val_mae_cp=" << lastValMae << "\n";

    std::string plotCmd = "python plot_training.py " + std::to_string(games) + " " +
                          std::to_string(maxPlies) + " " + std::to_string(epochs);
    int plotRc = std::system(plotCmd.c_str());
    if (plotRc != 0) {
        std::cout << "plot/HTML step failed (rc=" << plotRc << "); CSV artifacts are in the folder.\n";
    }
    return 0;
}
