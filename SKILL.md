---
name: gpu-picker
description: Picks the best cloud GPU to rent for a machine learning training job, using live prices and stock from Runpod, Vast.ai, Nebius, Lambda, Verda, Hyperstack, Crusoe, Modal, Beam, Thunder Compute and others, within limits such as budget, deadline, VRAM, region and provider reliability. Use this whenever someone wants to train or fine-tune a model (computer vision, speech recognition, LLM, diffusion, text to speech) and needs a GPU, asks which GPU to use or rent, what a training run will cost or how long it will take, whether a job fits on a given card, or how GPU clouds compare on price, even if they never say "cloud" or name a provider.
---

# GPU picker

Find the machine that finishes this training job best for the user's limits, using offers that exist right now. Prices and stock change by the hour, so take them from the script, never from memory.

The hourly price alone misleads. A card that costs twice as much per hour and runs three times as fast is cheaper. Rank on the cost and time of the **whole job**.

## 1. Learn the job

Read the training script, config and requirements before asking anything. You need:

| Need | Where to look | If unknown |
|---|---|---|
| Workload type | model class | see `references/sizing.md` |
| Peak VRAM | past logs, or a short test run | estimate it with `references/sizing.md`, and say it is an estimate |
| Run time on some GPU | past logs, or time a few hundred steps | see "Unknown run time" below |
| PyTorch version | requirements, lock file, Dockerfile | leave it out |
| Data size | dataset folder | leave it out |

Then the limits: what matters most (cost, speed or a balance), budget, deadline, region, and whether the data may sit on a stranger's machine. Ask only when the answer would change the pick and the files don't tell you. Otherwise assume `balanced` and say so.

Also read the script for anything that would crash it, above all at the end: saving, evaluation, export. A crash on a rented machine still costs money. Tell the user what you find, and don't change their code unasked.

### Unknown run time

Hours and totals built on a guess look exactly like real ones, so never pass an invented figure as `--ref-hours`. Use the first of these that works:

1. **Give only the limits.** With `--budget` or `--deadline` and no run time, the script adds a `Fits up to` column: the most work each machine can do within the limits. That needs no guess, and often shows the job fits with plenty to spare.
2. **Scale a published timing** for the same model, if you find one. Search twice, with a likely and a slow case, and call both estimates in the answer. If you know the work in A100-hours, pass it as `--ref-gpu "A100 80GB" --ref-hours <h>`.
3. **Offer to time a short run** on the pick, which costs cents.

## 2. Search

```bash
python3 scripts/find_gpus.py --workload vit --vram 22 --objective cost \
  --ref-gpu "RTX 4090" --ref-hours 9 --budget 15 --deadline 12 --data-gb 50
```

The path is relative to this skill's folder. It takes 10 to 50 seconds, needs no API key and never rents anything. `--help` lists every option. These matter most:

- `--vram` is per GPU and should include about 10% headroom, because a card never gives you all of its rated memory.
- `--gpus 1,2,4` compares machine sizes. Only use it if the training code supports multiple GPUs. More GPUs do not pool memory unless the code shards the model.
- `--torch 2.5` hides cards that version cannot run on. RTX 50-series, RTX PRO and B200/B300 need PyTorch 2.7 or newer.
- `--spot` adds interruptible machines, often far cheaper. Only suggest them if the job saves checkpoints and can resume.
- `--no-marketplace` skips machines owned by third-party hosts or by a cloud that isn't named. Use it for private, personal or licensed data.
- `--regulated` is for health, financial or similar data. It also hides clouds whose terms forbid such data. Run it with and without `--trust high`; if a much cheaper cloud appears only without it, show both and say what the extra money buys. No provider is confirmed as suitable: tell the user to get the right signed agreement first, such as a HIPAA BAA or a GDPR data processing agreement, and put that before the launch command.
- `--trust high` keeps only providers with an independent medal rating. Use it for long or important runs.
- `--link-mbps 100` counts upload time when the data comes from the user's own computer. The machine bills while it uploads.
- `--vcpus` (default 8 per GPU) matters for heavy image augmentation and audio decoding, where a slow CPU leaves the GPU idle.

If it says `NOTHING FITS`, read the "Filtered out" counts, relax the limit that removed the most, and tell the user which one you relaxed. If it says `NOT CHECKED`, tell the user which cloud is missing from the comparison.

## 3. Decide

Don't just repeat row 1.

- **Close results.** When the script says rows are too close to call, prefer the faster one, then confirmed stock, then higher trust. Paying 5% more to finish in half the time is usually right.
- **Estimated speeds.** `~` marks a speed scaled from a similar GPU. Choose it over a measured card only if it still wins with 15% taken off its speed.
- **Stock.** `?` means the provider doesn't publish stock, and `low` can sell out within a minute or two. Always give a second choice from a different cloud.
- **Marketplace hosts.** Each Vast.ai row shows the host's country, reliability score, end date and newest supported CUDA version. Check them against the job. Hosts can disappear, so advise saving checkpoints off the machine.

## 4. Answer

Good offers can sell out within minutes. If you spent more than a couple of minutes since the search, run it again before you answer.

Lead with one pick, then the evidence. Keep this shape:

```markdown
**Rent: <n>x <GPU> on <cloud>, $<x>/hour.** About <h> hours and $<total> for the whole run.

Why: <one or two sentences tied to their limits>

| Option | Cloud | GPU | $/hour | Hours | Total | Stock |
|---|---|---|---|---|---|---|
| Pick | ... |
| Backup (different cloud) | ... |
| Faster or cheaper | ... |

Based on: <VRAM figure and where it came from; run time and where it came from; what you assumed>
Prices checked <time>.
```

For private or regulated data, put the agreement they need above the table. If you give a launch command, also give the command that deletes the machine.

Without a run time, replace Hours and Total with `Fits up to` and `$/A100-h` (the cost of the work one A100 80GB does in an hour). Say in plain words what they mean for this job.

## 5. Launch, only if asked

Renting spends the user's money. Give the command from `references/providers.md`, and run it only after they approve that exact machine and price. Vast.ai offer numbers go stale within minutes, so search again just before launching, for example with `--providers vast --only-gpu "RTX 5090"`.

Set an automatic stop where the provider has one, but first make sure results are saved somewhere that survives it: some stops erase the disk. Once it is running, time a few hundred steps and compare with the estimate. If it is much slower, stop and pick again: a short test costs cents, and a wrong guess costs the whole run. When the job ends, save the results, then remind the user to delete the machine, since stopped ones can still charge for disk.

## References

- `references/sizing.md`: work out VRAM, workload type, CPU needs and GPU count. Read it when any of these is unknown.
- `references/providers.md`: launch commands, billing traps, how trust was judged, and how to add a GPU or provider. Read it before giving a launch command.
