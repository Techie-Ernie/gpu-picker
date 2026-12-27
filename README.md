# gpu-picker

An agent skill that finds the best cloud GPU to rent for a training job. It compares live offers from Runpod, Vast.ai, Nebius, Lambda, Verda, Hyperstack, Crusoe, Modal, Beam, Thunder Compute and others, and ranks them by the cost and time of the whole job.

## Install

```bash
gh repo clone Techie-Ernie/gpu-picker ~/.claude/skills/gpu-picker
```

Needs Python 3.9 or newer, with no other packages and no API keys. Runpod will need `RUNPOD_API_KEY` once its open price feed closes in early 2027.

## Use

Ask Claude Code something like "which GPU should I rent to fine-tune Whisper for under $10?", or type `/gpu-picker`.

The search also works on its own:

```bash
python3 scripts/find_gpus.py --workload asr --vram 21 --objective cost --ref-gpu "RTX 4090" --ref-hours 5
```

It only reads prices and never rents anything.

## Files

| Path | Contents |
|---|---|
| `SKILL.md` | Instructions the agent follows |
| `scripts/find_gpus.py` | Live search and ranking |
| `data/` | GPU speeds, provider reliability |
| `references/` | Sizing a job, launch commands, billing traps, sources |
| `tests/` | Offline tests: `python3 -m unittest discover -s tests` |

## Limits

- Speeds marked `~` are estimates, usually within 15% but sometimes 40% off. Speech recognition is the roughest.
- The launch commands follow the providers' documentation but have not been run.
- Provider ratings and launch details were checked on 2026-12-27.
