# Assets

This directory is reserved for demo assets. The CLI writes its generated
outputs (JSONL and self-contained HTML) to the directory passed via
`--out-dir`, which defaults to `demo-out/` and is git-ignored.

Every dataset produced by `robot-perception` itself is synthetic and generated
deterministically from a seed. The animations are rendered from public datasets
with the scripts in `scripts/hero/`, and carry their licences:

| file | data | licence |
| --- | --- | --- |
| `camera.webp` | KITTI tracking (changed: detections removed and image covered for 1.5 s, our output added) | CC BY-NC-SA 3.0 |
| `perception.webp` | CrowdBot_v2 (changed: half of the view removed for 2 s, our output added) | CC BY 4.0 |
| `compare_ab3dmot.gif`, `hero.webp` | CODa | CC BY-NC-SA 4.0 |
| `hero_mid360.webp` | GrandTour | MIT |
| `blind_side.gif` | CrowdBot_v2 (changed: half of the view removed for 2 s, tracks added) | CC BY 4.0 |

`hero.webp` and `hero_mid360.webp` are the GIFs of `render_hero.py`, made smaller with
`ffmpeg -i hero.gif -c:v libwebp_anim -quality 62 -compression_level 5 -loop 0 hero.webp`.
