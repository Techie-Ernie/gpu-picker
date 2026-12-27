# Providers

Contents: [coverage](#what-the-script-reads) · [billing traps](#billing-traps) · [launch commands](#launch-commands) · [private data](#private-and-regulated-data) · [trust](#how-trust-was-judged) · [upkeep](#upkeep)

Checked on 2026-12-27.

## What the script reads

| Source | Covers | Prices | Stock |
|---|---|---|---|
| Vast.ai | itself, verified hosts only | live | yes, exact machines |
| Runpod | Secure and Community Cloud | live | yes |
| Shadeform (reseller) | Lambda, Verda, Hyperstack, Crusoe, Scaleway, Vultr, DigitalOcean and smaller clouds | live | yes |
| Beam | serverless, plus whole machines | live | yes |
| Nebius | itself | live, spot included | no |
| Modal | serverless | live | no |
| Thunder Compute | itself | live | yes |

None of these needs an API key today. **Runpod is about to change:** its open GraphQL API is due to be retired in early 2027. The replacement needs a key with the `catalog:read` scope in `RUNPOD_API_KEY`. The script switches to it when that variable is set. That path was written from Runpod's documentation and has not been tried with a real key.

Not covered: AWS, Google Cloud, Azure and CoreWeave. They are reliable, but usually cost more for one GPU, and new accounts often have to request GPU quota first.

## Billing traps

- **Beam and Modal** charge for CPU and RAM on top of the GPU. The script includes them, using `--vcpus` and `--ram`. On Beam this can cost more than the GPU: an RTX 4090 listed at $0.69 comes to $1.77 with 4 vCPUs and 16 GB.
- **Modal** jobs can be interrupted by default. Avoiding that costs three times the base price. One run is limited to 24 hours, so longer jobs must resume from a checkpoint.
- **Beam** needs a $20/month plan, which includes $20 of use. Functions stop after one hour unless you set `timeout=-1`.
- **Vast.ai** hosts may charge per GB downloaded. The script adds this when you pass `--data-gb`. Each host also has an end date, which the script checks against the job length.
- **Runpod** charges for disk while a pod is stopped, at twice the running rate for volume disks. Community Cloud pods run on third-party machines.
- **Shadeform** bills you itself. The same machine can have a different price if you go to that cloud directly.
- **Nebius** asks for a first payment of at least $25. Spot machines can be stopped at any time.
- `--budget` hides Beam below $20 and Nebius below $25, because of those minimum payments.

## Launch commands

Run these only after the user approves the machine and the price. Replace the parts in capitals.

**Vast.ai**: use the number after `offer` in the last column.
```bash
pip install vastai && vastai set api-key KEY
vastai create instance OFFER_ID --image pytorch/pytorch --disk 100 --ssh --direct --cancel-unavail
vastai destroy instance INSTANCE_ID        # when finished
```

**Runpod**: use the GPU name exactly as the script prints it. For a `runpod-community` row, change `cloud` to `COMMUNITY`. SSH needs your public key saved in the Runpod account first.
```bash
curl -X POST https://api.runpod.io/v2/pods -H "Authorization: Bearer $RUNPOD_API_KEY" -H "Content-Type: application/json" -d '{
  "name": "training", "cloud": "SECURE", "image": "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",
  "gpu": {"id": "NVIDIA GeForce RTX 4090", "count": 1, "minVcpuCountPerGpu": 8, "minRamPerGpu": 32},
  "disk": 50, "mounts": {"persistent": {"size": 100, "path": "/workspace"}},
  "startSsh": true, "ports": ["22/tcp"], "stopAt": "2027-01-01T12:00:00Z"}'
curl -X DELETE https://api.runpod.io/v2/pods/POD_ID -H "Authorization: Bearer $RUNPOD_API_KEY"   # when finished
```
**Save everything under `/workspace`.** Stopping a pod, including through `stopAt`, erases the rest of the disk. Set `stopAt` well after the expected finish.

**Shadeform**: the script prints `TYPE in REGION`. `auto_delete` stops the spending even if everyone forgets, but it deletes the machine with everything on it. Copy checkpoints elsewhere during training, and set the limit to at least twice the expected cost.
```bash
curl -X POST https://api.shadeform.ai/v1/instances/create -H "X-API-KEY: $SHADEFORM_API_KEY" -H "Content-Type: application/json" -d '{
  "cloud": "hyperstack", "region": "REGION", "shade_instance_type": "TYPE", "name": "training",
  "auto_delete": {"spend_threshold": "25.00"}}'
```
When finished: `curl -X POST https://api.shadeform.ai/v1/instances/INSTANCE_ID/delete -H "X-API-KEY: $SHADEFORM_API_KEY"`. Shadeform calls Lambda `lambdalabs`. The other cloud names match the script's.

**Modal**
```python
import modal
app = modal.App("training")
image = modal.Image.debian_slim().pip_install("torch")
volume = modal.Volume.from_name("checkpoints", create_if_missing=True)

@app.function(gpu="H100", cpu=4, memory=32768, timeout=24 * 3600, image=image, volumes={"/ckpt": volume})
def train(): ...
```
Start it with `modal run --detach train.py`, so it survives a closed laptop.

**Beam**
```python
from beam import function, Volume

@function(gpu="RTX4090", cpu=8, memory="32Gi", timeout=-1, volumes=[Volume(name="checkpoints", mount_path="./ckpt")])
def train(): ...

if __name__ == "__main__":
    train.remote()
```
Beam's docs confirm the names `RTX4090`, `H100`, `A10G` and `T4`. For others, check `beam machine list`.

**Hyperstack directly**: this keeps Shadeform out of the contract. First create an environment and an SSH key pair in the [console](https://console.hyperstack.cloud).
```bash
curl https://infrahub-api.nexgencloud.com/v1/core/virtual-machines -H "api_key: $HYPERSTACK_API_KEY" -H "Content-Type: application/json" -d '{
  "name": "training", "environment_name": "ENVIRONMENT", "key_name": "KEYPAIR", "count": 1,
  "flavor_name": "n3-A100x1", "image_name": "Ubuntu Server 22.04 LTS R570 CUDA 12.8 with Docker", "assign_floating_ip": true}'
curl -X DELETE https://infrahub-api.nexgencloud.com/v1/core/virtual-machines/VM_ID -H "api_key: $HYPERSTACK_API_KEY"   # when finished
```
It has no automatic stop, so set a reminder. SSH also needs a firewall rule for port 22; limit it to the user's own IP address.

**Nebius and Thunder Compute**: use their consoles, <https://console.nebius.com> and <https://console.thundercompute.com>.

## Private and regulated data

- Vast.ai and Runpod Community Cloud run on third parties' machines. Beam doesn't name the cloud behind its whole machines. `--no-marketplace` hides all three.
- **Thunder Compute's terms** say its services may not be used where HIPAA or similar laws apply. **Beam's terms** allow health data only with a signed agreement, offered to Enterprise customers. `--regulated` hides both.
- **Shadeform decides who the agreement is with.** With `"shade_cloud": true` the machine is billed through Shadeform, so an agreement with the cloud itself may not cover the user. With `false` it runs in the user's own linked account at that cloud. For regulated data, use `false` or rent from the cloud directly.
- **Hyperstack's** [data processing agreement](https://hyperstack.cloud/data-processing) lists special category data, such as health data, as "not intended". It allows it only if the customer has judged the security measures suitable.
- The other providers' terms were not checked. Many sign data agreements only on enterprise plans, so the user has to ask.
- Deleting the machine is part of protecting the data: a stopped one still holds it.

## How trust was judged

The main evidence is SemiAnalysis's ClusterMAX 3.0 (September 2026, <https://www.clustermax.ai/v3>), an independent rating of 77 GPU clouds.

| Level | Rule | Providers |
|---|---|---|
| high | Medal tier | Nebius (Platinum), Lambda (Silver), Verda, Crusoe, Hyperstack, DigitalOcean (Bronze) |
| medium | "Participation" tier, or not rated but with a public status page | Runpod, Vast.ai, Vultr, Scaleway, Modal, Beam, Thunder Compute |
| low, hidden by default | Rated Underperforming, or no independent evidence | Massed Compute, Denvr, BoostRun, Excess Supply, IMWT |

**Limits of this evidence.** The chart itself says it ranks managed *clusters*, so a low tier does not mean a bad single-GPU rental. Shadeform, which bills for many of these machines, is in the Participation tier itself. Vendor blogs ranking their own competitors were ignored.

On Vast.ai, the individual host matters more than the company. The script keeps verified hosts with a reliability score of 0.98 or higher; raise it with `--min-reliability 0.995` for long runs.

## Upkeep

- **Add a GPU**: add one line to `data/gpus.json` with its VRAM, compute, bandwidth and the measured GPU it is most `like`. The file explains the fields. `GPU not in the speed table` in the output means one is missing, though MIG slices and old cards are left out on purpose.
- **Add a provider**: write a `src_NAME` function in `scripts/find_gpus.py` that returns `offer(...)` items, add it to `SOURCES`, and add a trust entry to `data/providers.json`.
- **After any change** run `python3 -m unittest discover -s tests` from the skill folder.

Speed data: [Lambda's PyTorch benchmarks](https://github.com/lambdal/deeplearning-benchmark), FP16 training on one GPU.
