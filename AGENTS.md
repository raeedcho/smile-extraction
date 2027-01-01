# smile-extraction agent instructions

smile_extract parses SMILE into pandas frames and converts sessions to NWB with `smile-to-nwb`. SMILE is the Batista lab's legacy rig format: one MATLAB struct per trial, one file per block. It's a closed format, and no new data is being recorded in it. Read the code for structure. This file covers what the code can't tell you.

## Decisions and references

- `docs/adr/001-nwb-conversion.md` settles the NWB conversion. Read it before touching the converter. It covers:
  - one file per session;
  - the Phasespace session clock and its validation;
  - the y-flip;
  - names that mirror Hapticore's export;
  - the v1 scope.
- `docs/Data Structure Format.pdf` describes SMILE's fields.
- Parsers take trials as `scipy.io.loadmat(simplify_cells=True)` returns them, falling back to mat73 for v7.3 files (`io.direct_load_smile_data`).
- SMILE stores millimeters and milliseconds. The NWB output uses meters and seconds.

## Commands

| Check | Command |
|---|---|
| Install | `pip install -e ".[dev]"`; add `nwb` to the extras for the converter once it exists |
| Tests | `pytest tests/ -v` |
| Real-data tests | `SMILE_DATA_DIR=<path> pytest -m realdata`. Local only; CI skips them |

The environment is already set up:
- in CI;
- in Copilot's cloud, by `.github/workflows/copilot-setup-steps.yml`;
- in the Claude action, by `.github/workflows/claude.yml`.

Don't install anything unless your task is a dependency change.

## Working rules

- **Pull requests:**
  - When your task comes from an issue, finish by opening a draft PR against main.
  - Start the description with `Closes #<n>`, then say what changed and list the verification commands you ran with their results.
  - If you can't finish, open the draft anyway and say what's left.
- **Scope:** do what the issue asks and nothing more. List follow-ups in the PR description.
- **Titles:** the PR title is the squash-merge commit message. Make it imperative and prefix it with the issue's ID, e.g. `SX.1: …`.
- **Fixes:** fix root causes. Don't skip or xfail tests to get to green.
- **Data:**
  - Never modify raw `.mat` files, and never commit real data.
  - Tests build synthetic trial dicts. Real sessions are reached only through `SMILE_DATA_DIR` in `realdata` tests.
- **ADRs:** settled decisions live in `docs/adr/`. Don't deviate from them silently.

## SMILE pitfalls

- **Transition frames:** `stateTransitions` frames are int16 milliseconds from trial start. Assert that they are non-negative and increasing, because a trial longer than 32.767 s would wrap.
- **Trial numbers:** `trialNumber` restarts with each block file. Session-wide trial numbers are assigned in time order across blocks.
- **Markers:** `rawPositions` holds rows for every Phasespace marker, so filter to `trackingMarker`. Frames can be missing.
- **Shared frame:** hand positions, targets, and the CST cursor share one frame. Transform all three together, or none.
- **Repeated states:** states repeat within trials. Never assume a state occurs once.
