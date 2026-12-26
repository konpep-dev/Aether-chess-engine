# Aether 1.0 Flash — Neural Chess Engine

Aether 1.0 Flash is a neural chess engine powered by **AetherNet**, a compact 768 → 128 → 64 → 1 multi-layer perceptron that evaluates chess positions from the side-to-move perspective. The network is trained via knowledge distillation on self-generated games, with a self-supervised iterative loop to reach expert-level strength.

## Features

- **Neural evaluator (AetherNet)**: 768 → 128 ReLU → 64 ReLU → 1 output (score in pawns). ~107k parameters, ~700k nodes/sec on CPU.
- **UCI compatible**: Drop into any chess GUI (Arena, CuteChess, BanksiaGUI, etc.).
- **Playable GUI**: Win32 GDI board with live search info, eval bar, move history, promotion picker.
- **Training GUI**: Live dashboard with config fields, presets (Low/Mid/High/Custom), Start/Stop, metrics, log, self-play option.
- **Multithreaded training**: Adam optimizer, cosine LR annealing, L2 weight decay, best-validation checkpoint restore.
- **Self-play data collection**: Engine plays against itself, saves positions for retraining.
- **Self-supervised knowledge distillation**: Deep search labels from self-play → retrain → iterate toward 2000+ Elo.
- **HTML reports**: Professional paper-style report with 8+ training plots and self-play section.
- **No GPU required**: Runs entirely on CPU.

## Architecture

```
Input: 768 binary features (12 piece types × 64 squares)
  ↓
Hidden 1: 128 neurons (ReLU)  — 98,432 params
  ↓
Hidden 2: 64 neurons (ReLU)   — 8,256 params
  ↓
Output: 1 neuron (linear)     — 65 params
  ↓
Total: 106,753 parameters
```

## Build

Requires MinGW (g++) on Windows.

```bat
build.bat
```

Produces: `aether.exe`, `aether_gui.exe`, `train_nn.exe`, `selfplay.exe`, `train_gui.exe`.

## Usage

### Play (UCI)
```bat
aether.exe
```
Then send UCI commands: `uci`, `isready`, `position startpos`, `go depth 12`.

### Play (GUI)
```bat
aether_gui.exe
```

### Train
```bat
train.bat 2000 100 14
```
Trains on 2,000 games / 100 plies / 14 epochs → rebuilds engine → self-play → report.

### Self-supervised cycle (toward 2000+ Elo)
```bat
selfplay.exe 50 120 80
python make_search_labels.py 50 100 8
train_nn.exe --epochs 14
build.bat
```
Repeat to iteratively improve.

### Training GUI
```bat
train_gui.bat
```

## Files

| File | Description |
|------|-------------|
| `aether_core.hpp` | Shared engine core (NN, search, TT, perft, UCI moves) |
| `aether.cpp` | UCI front-end |
| `aether_gui.cpp` | Win32 GDI playable GUI |
| `train_nn.cpp` | Trainer (distillation, multithreaded, plots, report) |
| `selfplay.cpp` | Self-play data collector |
| `train_gui.cpp` | Live training dashboard |
| `make_search_labels.py` | Search-based label generator |
| `plot_training.py` | 8+ plots + HTML report generator |
| `build.bat` | Build all executables |
| `train.bat` | Train → rebuild → self-play → report |
| `expert_cycle.bat` | Iterative self-play + retraining loop |
| `aether_nn_weights.hpp` | Embedded NN weights (auto-generated) |
| `aether_report.html` | Training report with charts |

## Reports

- `aether_report.html` — Full training report with 8+ figures and self-play section.
- `aether_flash_architecture.html` — Architecture & design report.
- `aether_distillation_report.html` — Knowledge distillation report.
- `aether_data_report.html` — Data & architecture report.

## Training Plots

![Training Curves](plots/training_curves.png)
![Prediction Scatter](plots/prediction_scatter.png)
![Residual Histogram](plots/residual_histogram.png)
![Weight Distributions](plots/weight_distributions.png)
![Learning Dynamics](plots/learning_dynamics.png)
![Error by Magnitude](plots/error_by_magnitude.png)
![Layer Parameters](plots/layer_parameters.png)
![Training Report](plots/training_report.png)
![Self-Play Evaluation](plots/selfplay_eval.png)

## License

MIT
