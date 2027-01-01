# ADR-001: Converting SMILE sessions to NWB

**Status:** Accepted
**Date:** 2026-12-31

## Context

SMILE writes one MATLAB struct per trial, one file per block, and several blocks per session. `docs/Data Structure Format.pdf` describes the fields, and smile_extract parses them into DataFrames.

Analyses are moving to NWB, read through trialframe (trialframe ADR-001), and Hapticore already exports NWB (hapticore ADR-025). The cst-machinery work will be published with its data and code, so the analysis code should run on the published files.

A check of `Prez_2022-07-22_cst-rtt.mat` (367 trials, one block) found:

- **No TDT clock in the file.** `rawTDT` and `udpData` are empty in every trial.
- **A Phasespace clock that works.** Each trial's `SyncParameters.phasespaceFrame`, taken `startTime` ms into the trial, comes from one 120 Hz counter.
  - Trial starts computed from it increase strictly.
  - The gap after each trial is 0.62–0.70 s (interquartile range), against a 0.5 s intertrial interval.
  - Over 46 minutes, trial ends agree with `Overview.date` to within its 1 s resolution, with no measurable difference in rate.
- **`Overview.date` is stamped when a trial ends,** not when it starts.
- **Numbering gaps.** 367 of 370 trials are present. `trialNumber` and the TDT `trialID` skip together where trials are missing.
- **One shared frame.** Hand, targets, and the CST cursor share one coordinate frame (y is 420 mm during holds). cst-gainlag's MATLAB converter (8ba91ae, December 2021) negated y on all three together. smile_extract's port kept only the target flip, in the legacy `parse_smile_meta`, and the hand flip is commented out.
- **Repeated states.** 100 of 367 trials re-enter the center-hold state.

## Decision

### Files

1. **One file per session, named for DANDI.**
   - Each session gets one NWB file covering all of the date's block files.
   - The name follows DANDI's layout: `sub-<subject>/sub-<subject>_ses-<YYYYMMDD>_<modalities>.nwb`.
   - Modalities are `behavior+ecephys` when sorted units are present and `behavior` otherwise.
2. **The `smile-to-nwb` CLI.**
   - The CLI lives in smile-extraction and writes the files using smile_extract's parsers.
   - It sets `source_script_file_name` to `smile_extract.nwb`. trialframe's reader detects the SMILE profile from this.
3. **Units in the same file.** The sorting in `_sorted.mat` files is final, so units go in the same file. Raw TDT data, if ever added, goes in its own file.

### Clock

4. **Within a block:**
   - Trial k starts at `phasespaceFrame_k / frequency − startTime_k / 1000` seconds, with `frequency` in Hz and SMILE's `startTime_k` in milliseconds.
   - Events and samples are placed relative to that start at 1 ms resolution, from `stateTransitions` frames and Phasespace sample times.
   - Placing a trial is good to one Phasespace frame, about 8 ms.
5. **Across blocks:**
   - Each block is placed by the wall-clock start of its first trial, which is `Overview.date` (a trial-end stamp) minus that trial's duration. This is good to 1 s.
   - `session_start_time` is the first block's first trial start, in America/New_York.
6. **Validation.** Each block must pass three checks:
   - trial starts increase strictly;
   - each gap is at least that trial's `intertrialInterval`;
   - trial ends agree with the differences in `Overview.date` to within 1.5 s.

   A block that fails stops the conversion. There is no fallback until a session needs one.

### Coordinates

7. **Meters, in SMILE's own frame.** Positions are not remapped onto Hapticore's lab frame (hapticore ADR-008).
8. **The y-flip.** For rig-1 sessions recorded before 2023-10-01, y is negated on hand positions, the CST cursor, and targets together.
   - The caller supplies the rig; cst-analysis keeps it in its dataset registry.
   - The converter checks the rig against the TDT block name's `rig<N>` prefix when there is one, and stops on a mismatch.
9. **`reference_frame`.** Each SpatialSeries' `reference_frame` says the data are in SMILE's Phasespace frame, in meters, and whether y was negated.

### Names

These mirror Hapticore's export (hapticore ADR-025 §16) where the concept matches, so trialframe's two profiles stay close.

10. **`trials`:**
    - `start_time` and `stop_time`;
    - `trial_number`: 1 to N across the session, in time order;
    - `smile_block`: the block file's tag;
    - `block_trial_number`: SMILE's `trialNumber`, with its gaps;
    - `tdt_trial_id`;
    - `trial_name`: the name of the SMILE state table;
    - `outcome`: `success`, `failure`, or `abort`, as smile_extract's `get_trial_result` returns it;
    - `condition_task`: `CST`, `RTT`, `DCO`, `CO`, and so on, from `trial_name`. The mapping table moves here from cst-machinery's `scripts/extract_normalized_data.py::trial_name_to_task`;
    - `condition_lambda`: CST's initial λ, NaN for other tasks.
11. **`epochs`:** one row per block file, with `smile_block` and `tdt_block`.
12. **`task_states`:** an NWB 2.10 EventsTable, written the way Hapticore's exporter writes its own.
    - Columns are `state` (the name as recorded), `state_index`, and `trial_number`.
    - Each trial's end is a row with state `end`.
    - There is no `event_code` column, since SMILE sent no per-state codes.
13. **`processing/behavior`:**
    - `Position/hand_position`: the tracking marker's samples as recorded, with no resampling or gap filling;
    - a `cursor` BehavioralTimeSeries holding `cst_cursor_position`, `cst_lambda`, and `cst_input`;
    - a `targets` DynamicTable with one row per trial and target, and columns `trial_number`, `target`, `x`, `y`, `radius`, and `height`.
14. **`units`:**
    - sorted units only (sort codes 1–30);
    - columns `spike_times`, `channel`, `unit`, `array`, and `electrodes`;
    - `obs_intervals` are the trial intervals, since SMILE saves spikes only within trials;
    - the electrode table is built from the subject's arrays.

### Metadata

15. **Subject YAML** uses the fields of Hapticore's `SubjectConfig`: `subject_id`, `species`, `sex`, `date_of_birth`, and `arrays`.
    - For monkeys recorded on both systems, `subject_id` matches Hapticore's.
    - An array may list its `channels` explicitly instead of giving `first_channel` and `n_channels`. On the TDT system, Prez's PMd sat on channels 1–32 and 96–128 (smile_extract's `get_array_channels`), which a contiguous range can't describe.
16. **Lab metadata** comes from the same `lab:` block as Hapticore's `configs/lab.yaml`. Missing DANDI fields warn, as Hapticore's exporter does.

### Scope

17. **v1 covers** the sessions cst-analysis uses, read from their `_sorted.mat` files.
18. **Left out of v1:**
    - eye data, LFP, raw broadband, and unsorted threshold crossings;
    - exclusions, which are analysis parameters and are applied downstream;
    - sessions older than the 2019 format document (SX.5).

## Rationale

**Publish what the code reads.** Converting at the end would publish files the analyses never ran on. Running them on the converter's output means the published code runs on the published data.

**Phasespace over the TDT clock.** The TDT counter isn't in the files, and recovering it would need the original tanks. The Phasespace counter is present, it agrees with the wall clock, and it is precise enough to place trials on a session timeline. Analyses align within trials at 1 ms regardless.

**Stop rather than guess.** A session that fails validation needs a person's judgment. A fallback written before one is needed would run unchecked.

**SMILE's own frame.** Remapping onto Hapticore's lab frame would need each rig's axis directions. It also buys nothing until positions from the two systems are compared. The joint flip keeps hand, cursor, and targets consistent, as the 2021 converter did.

**Mirror Hapticore's names.** The SMILE profile in trialframe's reader then differs from the Hapticore profile only where the data do.

**Settled data in the file, iterated choices downstream.** Sorting, task labels, and targets are settled, so they go in the file. Exclusion thresholds and smoothing change between analyses, so they stay in the analysis pipeline.

## Consequences

- SX.1 builds the CLI, the clock, trials, epochs, task states, and metadata. SX.2 adds hand, cursor, and targets. SX.3 adds units and electrodes. SX.5 designs support for older sessions.
- trialframe's TF.4 adds the SMILE profile against these names.
- cst-analysis's converted sessions will differ from cst-machinery's inputs in y's sign for Prez 2022-07-21. Its parity checks expect this.
- The mapping from trial names to tasks leaves cst-machinery.
- The subject schema here is a superset of Hapticore's. If Hapticore adopts explicit channel lists (IO.8), the two reconverge.
