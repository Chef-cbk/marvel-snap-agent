# marvel-snap-agent

A macOS card placement agent for **Marvel SNAP** that reads live game state from the screen, ranks card plays with a trainable policy, and executes drag-and-drop moves via macOS input events.

## Features

- **Screen Reading & Vision (`src/vision/`)**: Captures the SNAP window and parses game phase, turn counter, energy, lane scores, lane access, hand cards, revealed opponent cards, and cross-turn board memory (`BoardMemory`) using OpenCV, badge templates (`config/badges.npz`), deck/opponent signatures (`config/deck_signatures.npz`, `config/opponent_signatures.npz`), and macOS Vision OCR (with offline OpenCV fallback via `config/ocr_labels.npz`).
- **Offline Policy Training (`src/core/`)**: Trains and evaluates card placement policies on offline drills (`allocation`, `order`, and `shang-chi`) and saves checkpoints as `.npz` files under `runs/`.
- **Live Match Control (`src/control/`)**: Watches live matches, confirms drags, handles turn transitions, and optionally queues matches using macOS Quartz mouse control.
- **ROI Calibration & Diagnostics**: Includes `smoke_test.py` and `tools/calibrate_rois.py` for window detection, normalized coordinate grids, hand detection previews, and ROI overlay verification.

## Requirements

- **macOS** (uses `pyobjc-framework-Quartz`, `pyobjc-framework-Cocoa`, and `pyobjc-framework-Vision`)
- **Python 3**
- macOS **Screen Recording** and **Accessibility** permissions granted to your terminal/Python runtime (required for capturing the game window and sending mouse input)

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

All main workflows are run through `snap.py`:

### 1. Train a Policy Offline

```bash
# Train the default allocation drill (saves to runs/policy.npz)
python3 snap.py train --episodes 3000 --seed 42

# Train the placement order drill (saves to runs/policy-order.npz)
python3 snap.py train --drill order --episodes 3000 --seed 42

# Train the Shang-Chi opponent-targeting drill from runs/policy.npz (saves to runs/policy-opponent.npz)
python3 snap.py train --drill shang-chi --episodes 600 --seed 42

# Resume training from an existing checkpoint
python3 snap.py train --resume --episodes 1000
```

### 2. Evaluate a Policy

Compare a trained checkpoint against random placement on unseen drills:

```bash
python3 snap.py eval --episodes 500 --seed 2026
python3 snap.py eval --drill order --episodes 500 --seed 2026
python3 snap.py eval --drill shang-chi --episodes 1000 --seed 2026
```

The Shang-Chi evaluation loads `runs/policy-opponent.npz`. It also checks
36 fixed cases with equal lane totals, rotating six kinds of protection
through all six ordered lane pairs. These cases are scored separately from
the random drills.

### 3. Inspect a Screenshot

Read a saved screenshot and print the parsed game state (and top action proposal if a checkpoint exists):

```bash
python3 snap.py inspect --image assets/debug_captures/snap_raw.png
```

If macOS Vision fails, offline inspection and replay use OpenCV templates from
`config/ocr_labels.npz` and retry Vision after 30 seconds. The templates cover
End Turn, Retreat, turns 1/6 through 5/6, Final Turn, 23 location names, and
the lock rules for Kyln and Flooded. Other text stays unknown. An empty but
successful Vision result stays empty. Live `play` still requires working Vision.

### 4. Play a Live Match

```bash
# Dry-run / preview mode (reads the screen without sending mouse input)
python3 snap.py play

# Execute live moves until the match result screen
python3 snap.py play --execute

# Queue a new match and save decision traces + captures
python3 snap.py play --execute --queue --trace-dir runs/trace_01
```

Each match tracks revealed opponent cards across confirmed decisions. The trace
uses a match-local `track_id` for each card. A missing name can be recovered
from matching artwork (`remembered_name`). If a previously visible card drops
out, the reader checks nearby positions for a Power shield in the current
frame (`rechecked_badge`). An unreadable Power stays unknown.

Use `--model runs/policy-opponent.npz` to score visible Shang-Chi targets.
The trace lists playable lanes under `eligible_lanes` and those with a
potential target under `target_lanes`. Protection removes the target bonus
while keeping the placement available. The check uses recognized enemies,
the current location, earlier plays staged this turn, and tracked allies.

The trace keeps pending placements in `staged_plays`. A confirmed placement
with a known name must add one visible slot in its lane. On a later turn,
matching artwork lets the card enter `lane_access[].my_cards`. A unique
match can follow a card to another slot. Lost or ambiguous matches lose
their effects. Friendly and enemy track IDs are scoped separately.
`detected_cards` still counts all occupied friendly slots for capacity,
including unnamed cards, face-down cards, and pending plays.

For offline replay, create one `BoardMemory(reader)` from
`src.vision.board_memory` per match. Read confirmed frames in order with
`state = reader.read(frame)`. For friendly tracking, populate
`state.observation.staged` with the cumulative tuple of confirmed `Play`
objects for the current turn before calling `memory.update(state, frame)`.
Clear that tuple at the start of each turn. Rank the returned observation.
Single-image inspection has no placement history.

Key `play` options:
- `--model PATH`: Path to a trained `.npz` checkpoint (default: `runs/policy.npz`)
- `--config PATH`: Path to ROI config (default: `config/rois.yaml`)
- `--timeout SECONDS`: Overall timeout (default: `480`)
- `--wait SECONDS`: Stop after this many seconds without progress (default: `45`)

## Smoke Testing & ROI Calibration

Verify window detection, capture debug screenshots, and test drag coordinates:

```bash
# List visible windows
python3 smoke_test.py --list-windows

# Capture raw frame, normalized 0.1–0.9 grid, and hand detection preview
python3 smoke_test.py

# Automatically detect a playable card and drag it to lane 1 (0=left, 1=mid, 2=right)
python3 smoke_test.py --auto-card --lane 1
```

Overlay `config/rois.yaml` boxes and drop points onto a captured screenshot to verify alignment:

```bash
python3 tools/calibrate_rois.py \
  --image assets/debug_captures/snap_raw.png \
  --config config/rois.yaml \
  --out assets/debug_captures/snap_rois_preview.png
```

## Running Tests

```bash
python3 -m unittest discover -s tests
```

## Project Structure

```text
.
├── snap.py                    # Main CLI (train, eval, inspect, play)
├── smoke_test.py              # Window capture, hand preview, and drag smoke test
├── requirements.txt           # Python dependencies
├── PROGRESS.md                # Development progress log, replay metrics, and next steps
├── config/
│   ├── rois.yaml              # Normalized UI, lane, and hand ROI coordinates
│   ├── badges.npz             # Badge templates for vision recognition
│   ├── deck_signatures.npz    # Friendly hand card identity signatures
│   ├── opponent_signatures.npz # Opponent board art and power digit templates
│   ├── ocr_labels.npz         # Offline OpenCV OCR templates for inspect/replay
│   └── dino-tempo-deck.txt    # Reference deck list (Dino Tempo)
├── src/
│   ├── core/                  # Game state, card effects, policy, drills, macOS window lookup
│   ├── vision/                # Screen capture, OCR, badges, card/opponent readers, board memory
│   └── control/               # Live match loop and macOS mouse input helpers
├── tools/
│   └── calibrate_rois.py      # Renders ROI overlays onto screenshots
├── tests/                     # Unit tests (agent, OCR, board memory) and vision regression fixtures
└── assets/debug_captures/     # Sample debug screenshots and overlays
```
