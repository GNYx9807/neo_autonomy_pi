---
name: Feature Request
about: Suggest a focused enhancement or hardware-free improvement
title: "[Feature] "
labels: ["enhancement"]
assignees: ""
---

## Problem Statement
What limitation, gap, or friction point does this address?

## Proposed Solution
Describe the change you would like to see (CLI flag, module, test, UI change, etc.).

## Hardware & Safety Impact
- Does this require physical hardware (DJI Neo / Android phone / Pi 4B / DualSense) to test or use?
  - [ ] No (can be developed and verified offline)
  - [ ] Yes (requires hardware validation)
- Does this touch flight control (`core/pd_controller.py`), touch injection (`core/adb_bridge.py`), watchdogs, or failsafe release paths?
  - [ ] No
  - [ ] Yes (describe safety invariants and propeller-off test plan below)

## Alternatives Considered
Any simpler approaches or workarounds you considered.
