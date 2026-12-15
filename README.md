# marvel-snap-agent

A macOS card placement agent for **Marvel SNAP** that reads live game state from the screen, ranks card plays with a trainable policy, and executes drag-and-drop moves via macOS input events.

![Live Match Demo](assets/demo.gif)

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

The Shang-Chi evaluation loads `runs/policy-opponent.npz`. The random
drills use fully visible cards. It also checks 36 protection cases and
six cases with an unreadable badge across all ordered lane pairs.

Shang-Chi training freezes the base weights and trains the fallback for
uncertain removals. Both lanes total 12 Power. The policy sees a 10 and
an unreadable badge in one lane and three 4s in the other. The simulator
uses the hidden 2 when resolving the play. This keeps the fallback
trainable once all policies can score a clear removal directly.

### 3. Inspect a Screenshot

Read a saved screenshot and print the parsed game state (and top action proposal if a checkpoint exists):

```bash
python3 snap.py inspect --image assets/debug_captures/snap_raw.png
```

If macOS Vision fails, offline inspection and replay use OpenCV templates from
`config/ocr_labels.npz` and retry Vision after 30 seconds. The templates cover
End Turn, Retreat, turns 1/6 through 5/6, Final Turn, 26 location names, and
the lock rules for Kyln and Flooded. Other text stays unknown. An empty but
successful Vision result stays empty. Live `play` still requires working Vision.

#### Check hand names and Power against a new match

Use a fresh trace before calibrating on its images. Run from the project root.
For captures from a window other than 936 pixels tall, pass the original
pixel height with `--height` to both commands.

```bash
python3 -m tools.audit_hand --prepare runs/trace_01
# Review every frame and fill in runs/trace_01/hand-labels.jsonl.
python3 -m tools.audit_hand --trace runs/trace_01
```

Preparation suggests slots from the blue badges and leaves names and Power
blank. Check every slot against the PNG, including frames with no suggested
cards. Count from the left starting at 1, including dim cards in the numbering.
Keep only bright slots in `cards`, for example `{"2":["morph",0],"5":["spider_woman",8]}`.
Use the visible Power and a lowercase card ID even for unfamiliar cards.
Keep the image name and hash intact. The decision log only checks which
captures belong to the trace.

Each labeled slot counts once per frame. The report separates wrong readings
from missing values, counts missed slots as unread and lists extra detections
separately. It rejects exact pixel duplicates within a trace and against the
development archive and bundled sample. This cannot rule out different frames
from the same match. Record whether macOS Vision was available when comparing runs.

For regression checks, `python3 -m tools.audit_hand --archive` uses the visual
labels in `tests/fixtures/hand-labels.jsonl`. It requires the original local
`runs/` captures, which Git ignores. This set includes calibration images.

### 4. Play a Live Match

#### Local dashboard

1. Open SNAP on the Mac desktop. Pick the deck and game mode in the game.
2. Double-click `SNAP-Web.command` in Finder. Keep Terminal open. If the browser
   does not open, go to [localhost:8765](http://localhost:8765/).
3. Pick **Ka-Zar** (default) or **Dino Tempo** in **แผนการเล่น** to match the
   deck in SNAP. The selector changes the bot's strategy only and locks during a match.
   Once all four checks pass, click **เล่น 1 แมตช์**. The bot uses the selected
   mode, including any Ranked stakes, with the local `runs/policy-opponent.npz`.
   Keep SNAP in front while the bot controls the mouse.
4. **หยุดบอต** stops automation. It does not cancel matchmaking or retreat.
   Take over any active game. Changing focus away from SNAP can also stop the bot.
   Closing the tab leaves the server running. Press Ctrl+C in Terminal to quit.

To start the dashboard manually from the project directory, run
`.venv/bin/python -m tools.dashboard --open`. The server only listens on
127.0.0.1. It shows the ten most recent timestamped `runs/trace_*` folders,
confirmed placements, and lane scores from the latest decision. The displayed
scores can precede the final reveal. Cube changes remain pending until verified.
The log for each web run is saved beside its trace folder as `<trace-name>.log`.
Each new decision records the strategy in `deck`. Older logs without this field
remain unlabeled. Restart the dashboard process after updating its Python code.

#### Ka-Zar strategy

The dashboard shows the selected deck's twelve cards under the readiness
checks. The supplied deck code and list are in [config/kazar-deck.txt](config/kazar-deck.txt).
Select the matching deck in SNAP. The hand reader has artwork references for
11 of the 12 cards in this list. Sword Master and unrecognized variants rely
on name OCR. The planner uses the Cost and Power shown on the current badges.

With a recognized hand, the planner compares sequences of legal plays for the
current turn, keeping up to 24 prefixes at each depth. It scores two-lane
leads, early setup cards, discard risks and the existing model's first-move
estimate. The score is a heuristic. No new checkpoint is required. Only the
first move is executed, and the bot reads the screen again before continuing.

- `kazar_plan` records the planned sequence, score, projected margins, possible
  discards and remaining hand size range. Each slot is one-based in the hand
  **at that step**. The original checkpoint estimate is still in `chosen_q`.
- `zoo_projections` estimates each individual choice followed by End Turn.
  It tracks Ka-Zar and Blue Marvel buffs, Ant-Man, Angela, Bishop, Strong Guy
  and Squirrel Girl. Squirrels can fill a lane but do not trigger play effects.
  The vision reader checks new slots for matching artwork after the reveal.
- At Dark Dimension, the Ka-Zar planner reserves occupied slots and keeps
  confirmed plays from prior turns in `deferred_plays`. It counts their Power
  and effects in the final projection after ordinary plays resolve. It drops
  this history if the location changes or too few face-down slots remain.
  The projection excludes unknown hidden cards on either side.
- Blade and Sword Master resolve after all staged cards leave the hand.
  Sword Master uses visible hand costs. Unknown costs and multiple possible
  targets produce branches. A new Strong Guy bonus requires every branch to
  finish with at most one card. Enemy plays and unexpected card generation
  can still change the outcome.

#### Direct launch

On macOS, select Ka-Zar and the game mode in SNAP, then double-click `Play-SNAP.command`
in Finder. Press Return to queue one match with `runs/policy-opponent.npz`.
The launcher uses the project's `.venv` and saves a timestamped trace under
`runs/`. Keep SNAP in front while it plays. Press Ctrl+C at the prompt to cancel.
If a restricted shell cannot see the desktop, use Terminal on the logged-in Mac.

```bash
# Dry-run / preview mode (reads the screen without sending mouse input)
python3 snap.py play

# Execute live moves until the match result screen
python3 snap.py play --execute

# Queue a new match and save decision traces + captures
python3 snap.py play --execute --queue --trace-dir runs/trace_01
```

After at least one live decision, an executed trace saves the confirmed results
screen as `finish.png` and the outcome as `result.json`. Verify the stake on
the screenshot and set `cube_delta` to the signed change (positive for a win,
negative for a loss, zero for a draw). Leave it null when uncertain.

`python3 -m tools.match_report runs/trace_01 runs/trace_02` reports wins over
all selected games including draws. Net cubes stay pending if any stake is
unknown. With no arguments the command checks the nine reviewed historical
matches against the local logs and reports the Ranked-labeled subset separately.

Each match tracks revealed opponent cards across confirmed decisions. The trace
uses a match-local `track_id` for each card. A missing name can be recovered
from matching artwork (`remembered_name`). If a previously visible card drops
out, the reader checks nearby positions for a Power shield in the current
frame (`rechecked_badge`). An unreadable Power stays unknown.

All three policies score clear Shang-Chi targets. The opponent model
also has a learned bonus for a visible target with uncertain removal.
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

Each confirmed friendly card has a `power` field in the lane, the policy's
`my_cards`, and the decision trace. The reader checks its current shield
on every frame, including after a move or a buff. If a nameplate obscures
the digits, the reader checks the whole number against the friendly
shield templates in `config/badges.npz`. An uncertain reading becomes
`null` in the trace. The card keeps its identity while its art matches.
Lane scores are read separately and can include location bonuses.

For Baxter Building, `inspect` and the decision trace report
`location_bonuses` with the source lane, the other two lanes, the leader
and `power_per_lane`. Lane numbers in these reports start at 1. The
leader receives 4 Power in each other lane. A tie gives 0. An unreadable
source score leaves the leader and bonus `null`, even if the badge colors
suggest a lead. Live decisions recalculate the bonus after score confirmation.
The displayed totals already include it, so the reader preserves the
displayed margins and individual card Power.

All three policies estimate how a play at Baxter Building changes the
other two margins. Catching up to a tie removes the opponent's 4 Power
from each lane. Taking the lead from behind also adds our 4, improving
each margin by 8. Keeping the lead adds nothing. Known Power staged at
Baxter this turn counts toward the starting point for every choice,
including End Turn.

Shang-Chi can remove a single visible, unprotected enemy with at least
10 Power in any offered lane. The policy adds the enemy's current Power
to that lane's margin once, then checks who leads Baxter if present.
It never infers a target from a lane total. Multiple targets or an
unreadable badge on another vulnerable enemy leave the removed amount
uncertain. Only then can a visible target earn the opponent model's
fallback bonus. Armor and Cosmo block removal on either side. Colossus
protects itself. Wakanda, Knowhere and Deep Space also block removal.

`shang_chi_projections` in `inspect` and decision traces separates the new
card's `played_power` from `destroyed_enemy_power`. A missing friendly
badge leaves `played_power` null. A confirmed enemy loss still counts.
Pending cards resolve in placement order. Their removals appear in
`staged_destroyed_power_by_lane` for each choice and End Turn. A second
Shang-Chi cannot claim the same lone target.

All three policies evaluate Spider-Woman in every offered lane, including
boards without Baxter Building. Each vulnerable revealed enemy loses 1
Power per trigger, even if its badge is unreadable. With three targets,
an 8-Power Spider-Woman improves the lane margin by 11 before other
effects. With no visible targets the forecast counts only her own Power.
Cosmo on either side, Knowhere and Deep Space block the reveal.
Colossus protects only itself. Armor allows the reduction. Kamar-Taj
repeats the effect if it is still present when Spider-Woman reveals.

Staged plays resolve in order. A pending Spider-Woman can take a
10-Power card below Shang-Chi's threshold. If Shang-Chi reveals first,
Spider-Woman affects only the survivors. The next turn starts from the
newly observed scores and badges.

`spider_woman_projections` in `inspect` and the decision trace separates
the new card's `played_power` from its `reduced_enemy_power`. An unreadable
friendly badge leaves `played_power` null. The visible enemy count still
determines the reduction. With a pending Spider-Woman, each choice and
End Turn includes `staged_reductions_by_lane`. These amounts already
contribute to `projected_margins`, including at Baxter Building.

When the usual artwork crops miss a card in a crowded hand, the reader
tries a shorter crop at several higher positions before checking the
nameplate with OCR. The retry uses the same confidence and margin
requirements as the fine alignment pass. Cost and Power are read
independently, so a buffed Agent 13 keeps its card effect.

For playable cards in hand, the reader distinguishes a bright 8 from
0 by checking for two holes in one digit and a matching template.
For green buffs, the reader enlarges the padded shield and compares
each digit with the lane digit templates at seven contrast thresholds.
Once two digits appear, at least three readings must agree on the pair
with no conflicting pair. A lone green 0 or 1 must sit between both
visible shield edges. An unresolved green badge skips cropped OCR so
a partly covered 10 or 11 cannot be retried as a single digit.

A bright gold rim can surround a green number. If the gold reading
fails, the reader checks the central third of the shield. It retries
when this region contains enough green ink for a digit. Gold in the
center blocks the retry unless the green channel is strong enough to
identify a yellow highlight on a green stroke. A patch touching the
numeral or covering most of one side cannot count as a rim around a
lone 0 or 1.

If the whole badge is unclear, the reader checks white and green
digits separately on the enlarged shield. It measures the position
of the numeral itself so nearby highlights cannot shift its center.
The digit can sit up to a quarter of the crop width off center if
there is enough orange shield on both sides. A minus aligned with
the middle half of the numeral or a second digit blocks a single-digit
reading. At least three thresholds must agree with no conflicts.

For a white two-digit Power such as Agatha Harkness's 12, the reader
checks six brightness thresholds. At least three must agree on the
pair. White and green readings cannot be combined. A lone white 1
needs both shield edges, and a bright 2 matched by the whole-badge
template is rechecked on the wider crop when available. At the frame
edge, a low-contrast strip covering either outer quarter of the crop
blocks a single-digit match. Unresolved white lettering skips cropped
OCR so the remaining half of a 12 cannot be retried as 1 or 2.

On Gambit's Power badge, the purple overlay can break the lower loop
of a white 6. The reader matches the shape against a calibrated sample
and checks the original pixels for a minus sign or a second digit.
Both sides must still contain orange shield pixels before the reader
counts pink pixels as part of the shield. The check uses the badge
alone and does not depend on the card name.

Faint green pixels can close the upper gap of a small 6. If a
candidate 8 matches a 6 when only the bright green strokes remain,
the reader discards that reading. The policy uses the displayed Power,
so Shang-Chi with a green 4 contributes 4 before location effects.

Glare can weaken the color contrast along the lower edge of Cable's
Power badge. If the contrast pass finds an unclear green digit and
fewer than three readings, the reader checks green brightness at nine
levels. This pass needs three matching readings of its own. A conflicting
reading, a minus sign or evidence of two digits blocks a single result.

A gold rim can make a white Power digit look off-center, as on Maverick.
If four or more gold thresholds agree on one digit, the reader checks
the full badge for a separate white numeral. It ignores disconnected
highlights above and below the digit, but keeps a nearby minus sign
or second digit. The white brightness readings must confirm the same
value before the reader accepts it.

For Devil Dinosaur's gold Power digits, the reader expands the crop
vertically to accommodate tilted cards and checks five color thresholds.
If just one threshold identifies both digits, the reader also checks
the adjacent half steps within the original range. At least two readings
must agree on the pair with no conflicts. A single gold digit needs four
matching readings, visible shield background on both sides and at least
90% of the gold lettering in one connected shape. Even a thin remaining
stroke can block cropped OCR so a partly hidden 16 or 20 stays unknown.

All three policies estimate Devil Dinosaur's Power at the end of the
current turn. Its hand badge already excludes the card itself. With
seven cards in hand, a badge of 16 stays at 16 on a normal play. One
more card played drops it to 14. A copy returned by Cloning Vats
restores 2 Power. The policy uses each staged badge at the time of
placement, preserving other buffs. Revealed Dinosaurs, including
confirmed copies, start from the displayed lane totals. Each gains
or loses 2 per card relative to the hand at the start of the turn.
Deep Space and Isle of Silence disable this bonus. The policy checks
the Baxter leader after these changes, even for plays in another lane.

The forecast resolves Agent 13, Moon Girl and Cloning Vats in order,
up to seven cards. It respects Cosmo, Knowhere and Kamar-Taj. It skips
unconfirmed draws, other hand effects and the next turn's draw. An
unreadable badge still counts as a card leaving the hand. Its estimated
Power stays out of the Dinosaur lane totals.

`devil_dinosaur_projections` in the trace lists `hand_size_after`,
`revealed_power_change` and `staged_power` by lane, the new Dinosaur's
`played_power` when available, and the resulting `projected_margins`.
End Turn has a null slot and lane. Single-frame `inspect` can project
plays from the hand. Live decisions also have placement history and
confirmed friendly cards from board memory.

For new plays with readable Power, all three policies subtract 2 at
Necrosha and 1 at Sewer System. Power can go below zero. The same
adjustment applies to pending plays, including Devil Dinosaur after
accounting for changes in hand size. Scores and revealed cards already
include the penalty, so their displayed values stay intact. Colossus
resists the reduction. Jotunheim has a separate end-of-turn effect
outside this estimate.

If Scarlet Witch replaces the location, the forecast drops its penalty
for all new plays there. An earlier Cosmo blocks the replacement. The
forecast leaves existing lane scores unchanged and skips the unknown
replacement's effect. In `inspect` and decision traces,
`location_power_projections` reports the new play's signed `power_change`,
its resulting `played_power`, and `staged_power_changes` summed by lane.
An End Turn entry shows pending penalties with a null slot and lane.

All three policies compare ending the turn with playing one more card.
Each active friendly Sunspot gains 1 Power per unspent Energy this turn.
The forecast counts revealed copies, staged cards and the proposed
Sunspot. The Energy badge already reflects staged plays, so only the
proposed card's displayed Cost is deducted. Deep Space disables the
gain. Prior buffs stay in the displayed scores. The policy checks
Baxter Building after applying these gains and any location penalties.

`sunspot_projections` in `inspect` and decision traces reports
`unspent_energy`, `bonus_by_lane` and `projected_margins`. The new
card's `played_power` includes its own `played_bonus` and any placement
penalty. An unknown Cost gives null `unspent_energy` and no assumed
gain. With a staged or revealed Sunspot, End Turn has a null slot and
lane.

Ironheart gives +3 Power to each of up to two other allies. The
forecast counts occupied friendly slots, including unnamed cards.
It removes staged plays from that count and adds them back in reveal
order. Only cards revealed before each Ironheart can receive its buff.
Cosmo, Knowhere and Deep Space can block the effect. Each Kamar-Taj
trigger selects its own targets.

For more than two eligible allies, the forecast assumes every distinct
pair is equally likely. It groups pairs by their lane bonuses, resolves
Baxter Building and scores each resulting board before averaging the
scores. With three allies on the left and one in the middle, the left
lane gets at least +3. Half the pairs give it +6. The other half split
the buff between left and middle.

`ironheart_projections` lists the eligible counts and trigger count
for each reveal. `guaranteed_bonus_by_lane` gives the minimum for each
lane, and `expected_bonus_by_lane` gives the weighted average. Each
entry in `outcomes` includes its own `projected_margins` and the number
of target selections (`ways`) producing it. The top-level margins are
averages. Single-image inspection assumes visible allies have revealed.
Live decisions use the confirmed placement order. The forecast leaves
out new opposing plays and unconfirmed copies.

`inspect` and the decision trace list `baxter_projections` for plays
at Baxter. For Spider-Woman, `reduced_enemy_power` is the total Power
lost by enemies in the chosen lane, including zero when blocked.
The report also includes alternative lanes with vulnerable targets
for Spider-Woman or for a Shang-Chi with a clear target at Baxter. All three
policies compare those choices by projected margins. Each projected
removal records `destroyed_enemy_power` and replaces the opponent
model's learned target bonus for that play. The trace includes only
plays offered to the policy.
`projected_margins` lists all three lanes from left to right.
`margin_change_per_other_lane` measures the extra effect of that play
after staged plays. The estimate skips unknown source scores,
multiple Baxter locations, and plays at Baxter with unreadable Power
or a location replacement effect. If such a play
is already staged there, the policy skips the projection for this decision.

On Sinister London, the reader checks for a copy at the next turn.
It must see the location across the turn boundary, the newly revealed
original in its slot, and one matching new card in another lane. The
copy gets its own `track_id` and records the original's ID in
`copied_from_track_id`. Each card's effects follow its own artwork.
If several cards could be the source or destination, the reader leaves
the new card unnamed.

When Central Park appears between turns, the reader checks each friendly
lane independently. It needs a higher card count and exactly one new,
unmatched slot with recognizable Squirrel artwork in that lane. Each
Squirrel gets its own `track_id` and `generated_by_location_id` set to
`central_park`. If Central Park is already visible
in the first frame, the reader cannot confirm the spawn.

Savage Land can be recognized on the first confirmed frame of turn 1,
before any plays are staged. The reader requires exactly two occupied
slots in that lane and a Raptor artwork match in each. On later turns
it needs a change to Savage Land and two new slots in that lane. The
Raptors keep separate track IDs and share `generated_by_location_id`
of `savage_land`. Each shield is read independently.

For offline replay, create one `BoardMemory(reader)` from
`src.vision.board_memory` per match. Read confirmed frames in order with
`state = reader.read(frame)`. For friendly tracking, populate
`state.observation.staged` with the cumulative tuple of confirmed `Play`
objects for the current turn before calling `memory.update(state, frame)`.
Clear that tuple at the start of each turn. Rank the returned observation.
Single-image inspection has no placement history.

Key `play` options:
- `--model PATH`: Path to a trained `.npz` checkpoint (default: `runs/policy.npz`)
- `--deck kazar` or `--deck dino-tempo` selects the strategy for `play` and `inspect`. The default is `kazar`.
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
│   ├── kazar-deck.txt         # Default Ka-Zar deck and import code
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
