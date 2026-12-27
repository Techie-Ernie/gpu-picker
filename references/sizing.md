# Sizing a training job

## Workload type

This picks which benchmark predicts the GPU's speed.

| `--workload` | Use for |
|---|---|
| `vision` | CNNs: ResNet, EfficientNet, YOLO, Mask R-CNN, U-Net segmentation |
| `vit` | Transformer vision: ViT, DINO, DETR family, RF-DETR, SAM, CLIP |
| `asr` | Speech recognition: Whisper, wav2vec 2.0, Conformer, Parakeet, Canary |
| `tts` | Speech synthesis, vocoders |
| `llm` | Language models, embedding models, vision-language models |
| `diffusion` | Image or video diffusion |
| `other` | Anything else |

**How good is the match?** The speeds come from SSD and ResNet-50 (`vision`), BERT fine-tuning (`transformer`) and Tacotron 2 and WaveGlow (`speech`). No public ASR *training* benchmark was found across these GPUs, so `asr` averages the transformer and speech figures. Treat ASR hours as rougher than the others and time a short run.

## VRAM: measure if you can

Memory grows in a straight line with batch size, so two short runs give you the answer for any batch size. Any GPU that fits a small batch will do.

```python
import torch

def peak_gb(batch, steps=5):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    for _ in range(steps):
        train_step(batch)            # the real step: forward, backward, optimizer
    return torch.cuda.max_memory_reserved() / 1e9

a, b = peak_gb(make_batch(2)), peak_gb(make_batch(4))
per_sample = (b - a) / 2
fixed = a - 2 * per_sample
print(f"batch 16 needs about {(fixed + 16 * per_sample) * 1.1:.1f} GB with headroom")
```

Use the largest inputs you will train on: the highest image resolution, or the longest audio clip. A run that fits on average still crashes on its longest batch.

Two settings change what you are looking for:
- **Multi-scale training** (common in detectors such as RF-DETR and YOLO) also trains above the size you set. The largest size decides the peak.
- **Automatic batch size** fits itself to the card, so there is no fixed requirement. Set `--vram` to what a workable small batch needs. A bigger card then trains with bigger batches, not just faster.

## VRAM: estimate if you cannot

Total = weights and optimizer + activations + about 1 GB for CUDA, then add 10%.

**Weights and optimizer**, per billion parameters:

| Method | GB |
|---|---|
| Full training, Adam, mixed precision (weights kept in 32-bit) | 16 |
| Full training, 8-bit Adam, weights kept in 32-bit | 10 |
| LoRA on 16-bit weights | 2, plus 16 per billion *trainable* parameters |
| QLoRA on 4-bit weights | about 0.6, plus the same for trainable parameters |

**Activations** depend on the model and dominate in vision and speech. They grow with batch size, with image *area* (double the side length, four times the memory) and with audio length. Transformers without an efficient attention kernel grow faster than that. There is no reliable formula, so give a range and say it is an estimate.

If the estimate lands just above a card's size, these reduce memory, cheapest first:
1. BF16 mixed precision, if not already on.
2. A smaller batch with gradient accumulation. The result is nearly the same, except for models with batch norm.
3. Gradient checkpointing: much less activation memory for roughly 20 to 35% more time.

Dropping one card size this way often saves more than any provider choice.

## CPU

Watch `nvidia-smi` during a test run. If GPU use keeps falling below about 80%, the data pipeline is the limit and a faster GPU will not help. Raise `--vcpus`, move augmentation to the GPU, or precompute features (log-mel spectrograms for speech).

## One GPU or several

Start with one. Go to several only when one cannot meet the deadline or hold the model. The script assumes 93% efficiency on 2 GPUs, 90% on 4 and 85% on 8, based on Lambda's measurements. Consumer cards such as the RTX 4090 did worse on transformers (83% on 2).
