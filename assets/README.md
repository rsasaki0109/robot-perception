# Assets

This directory is reserved for demo assets. The CLI writes its generated
outputs (JSONL and self-contained HTML) to the directory passed via
`--out-dir`, which defaults to `demo-out/` and is git-ignored.

Every dataset produced by `robot-perception` itself is synthetic and generated
deterministically from a seed. The animations are rendered from public datasets
with the scripts in `scripts/hero/`, and carry their licences:

| file | data | licence |
| --- | --- | --- |
| `compare_ab3dmot.gif`, `hero.gif` | CODa | CC BY-NC-SA 4.0 |
| `hero_mid360.gif` | GrandTour | MIT |
| `blind_side.gif` | CrowdBot_v2 (changed: half of the view removed for 2 s, tracks added) | CC BY 4.0 |
