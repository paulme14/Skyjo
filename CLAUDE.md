# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A pure-NumPy implementation of an AI agent that learns to play the **Skyjo** card game using an evolutionary strategy (no gradient descent, no deep learning framework). Two competing implementations exist in parallel.

## Aktiver Arbeitsbereich (WICHTIG)

Der User arbeitet derzeit ausschließlich an der One-Hot-Implementierung und dort
konkret in `One_Hot_Two_hidden/train_with_one_hot_v2.py`.

- Änderungen NUR in `One_Hot_Two_hidden/train_with_one_hot_v2.py` vornehmen.
- Falls eine Änderung in einer anderen Datei (z.B. `skyjo_engine_for_one_hot.py`,
  `skyjo_brain_two_hidden.py`, andere Trainer) wirklich notwendig erscheint:
  **vorher ausdrücklich beim User nachfragen** und Begründung liefern.
- Root-Implementierung (`/skyjo_engine.py`, `/skyjo_brain.py`, `/train_brain.py`)
  und `train_with_one_hot.py` (v1) sind aktuell nicht in Bearbeitung.

## Running the Code

```powershell
# Activate virtual environment
.venv\Scripts\Activate.ps1

# Train the root implementation (resumes from checkpoint automatically)
python train_brain.py

# Train the one-hot implementation
python One_Hot_Two_hidden/train_with_one_hot.py

# Play interactively against the trained champion
python play_against_champ.py

# Run smoke tests (root implementation)
python test_brain.py

# Run smoke tests (one-hot implementation)
python One_Hot_Two_hidden/test_one_hot.py
```

## Architecture

### Two Parallel Implementations

| | Root (`/`) | One-Hot (`One_Hot_Two_hidden/`) |
|---|---|---|
| **Network** | Input(39) → Hidden(128, ReLU) → 2 output heads | Input(644) → Hidden1(128) → Hidden2(64) → Output(26) |
| **Output** | Phase-specific heads: 2 logits (phase 1) + 24 logits (phase 2) | Single 26-logit head for all actions |
| **State** | Raw card values | One-hot encoded per card (17 bins: values −2..12 + hidden + removed) |
| **Population** | 100 agents | 50 agents |
| **Mutation rate** | 15% | 2% |

### Evolutionary Loop (both implementations)

1. Evaluate each brain by playing N games against other brains
2. Rank by fitness score (own score vs. opponent scores + bonuses/penalties)
3. Top K survivors breed the next generation via copy + mutation
4. Top E elite brains are preserved unchanged (elitism)
5. Repeat; checkpoint saved each generation

### Game Engine

3-player Skyjo with 12-card boards (3×4 grid). Each turn has two mandatory phases:
- **Phase 1**: Draw from discard pile or deck (2 actions)
- **Phase 2**: Swap drawn card with a board slot, OR reveal a hidden card and discard the drawn card (24 actions)

Visibility mask uses three states: `0=hidden`, `1=visible`, `2=removed`. Columns where all 3 revealed cards match are automatically removed. The finisher's score is doubled if they don't have the lowest score.

### State Encoding (One-Hot variant)

`translate_state()` in [One_Hot_Two_hidden/train_with_one_hot.py](One_Hot_Two_hidden/train_with_one_hot.py) converts game state to 644 dimensions:
- 36 cards × 17 bins each = 612 (bins: card values −2..+12, hidden, removed)
- Discard top card: 15 bins
- Held card (phase 2 only): 15 bins
- Last-round flag: 1
- Current phase: 1

### Key Files

- [skyjo_engine.py](skyjo_engine.py) — canonical game rules; `One_Hot_Two_hidden/skyjo_engine_for_one_hot.py` is a copy
- [skyjo_brain.py](skyjo_brain.py) — single hidden-layer network with `predict()`, `mutate()`, `save()`/`load()`
- [train_brain.py](train_brain.py) — main evolutionary training loop; reads `last_generation.txt` to resume
- [One_Hot_Two_hidden/skyjo_brain_two_hidden.py](One_Hot_Two_hidden/skyjo_brain_two_hidden.py) — two-hidden-layer variant
- [One_Hot_Two_hidden/train_with_one_hot.py](One_Hot_Two_hidden/train_with_one_hot.py) — one-hot training loop with richer fitness function

### Fitness Functions

**Root**: `fitness = -own_score - mean(opponent_scores) + win_bonus - high_score_penalty`

**One-Hot** (more complex):
- Base: `100 - own_score + mean(opponent_scores)`
- Bonus: exponential reward for cards opened (multiplier 20)
- Penalty: −10 per illegal action attempted, −800 per timed-out game
- Win bonus: +100 for being the finisher

### Checkpointing

- Root: `Champions/overall_best_brain.npz`, generation counter in `last_generation.txt`
- One-Hot: `One_Hot_Two_hidden/Brains/best_global_brain.npz`, training history in `One_Hot_Two_hidden/Tracking/training_tracking.npz`

## Dependencies

Only `numpy` and Python stdlib (`random`, `time`, `copy`). No ML frameworks.
