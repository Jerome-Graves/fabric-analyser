# Hardware

Electronics for the Fabric Analyser control board and its encoder daughter board.

> Provenance: these are the **v1** ("Fabric Analyser") design files, which the current
> build inherits. Confirm any v2 revisions before manufacturing.

## Overview schematic

![Control-board overview schematic](../docs/figures/schematic_overview.png)
*12 V input and LED MOSFET (PWM) driver, two encoder connectors, the Pico core, and three
TMC2209 stepper axes (roll, pitch, yaw) on a shared UART chain with per-axis power connectors.
Full source: `schematic_overview.pdf` and the KiCad project in `pcb/`.*

## Contents

- `pcb/` - main control board (KiCad). Raspberry Pi Pico 2 W (RP2350) core, three TMC2209
  stepper axes, LED MOSFET driver, and power. Hierarchical sheets: `pico_core`,
  `tmc2209_axis`, `light_mosfet`, `encoder_spi`, power. Includes the `.step` 3D model.
- `as5600-daughter-board/` - AS5600 magnetic absolute-encoder daughter board (KiCad + STEP).
- `cnc/` - DXF copper/mask/edge exports and MakeraCAM (`.mkc`) jobs for in-house PCB milling.
- `Fabric_Analyser_PCB.pdf` - schematic / PCB export for quick viewing.
- `schematic_overview.pdf` - simplified single-sheet control-board schematic (shown above).

## To do before publishing

- Export a fresh **schematic PDF** and a **BOM with manufacturer part numbers**.
- Confirm the TMC2209 UART pin mapping (the `Serial1` pins are configured in firmware but
  not obvious from the `.ino` header).
- The `encoder_spi.kicad_sch` sheet is a near-empty stub and `power` is only present as an
  autosave; tidy the hierarchical sheets before a public release.
- Regenerate Gerbers/drill if the board is to be ordered from a fab rather than milled.
