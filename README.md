<center>
  <img src="logo.png" style="width: 128px; height:auto; border-radius: 16px;"/>
</center>

# be-as-a-bot

## Installation

擴充功能的安裝方式請見 [`extension/README.md`](extension/README.md)。

## Model for OCR

ResNet-18 + 1-layer Transformer encoder + CTC. Network Slimming removed 80% of the channels inside the ResNet-18 blocks, and the Transformer's linear layers are factorized to rank 64.

| Item | Details |
|---|---|
| Input | Grayscale, 1×64×160 |
| Backbone | ResNet-18 conv1–layer3 (ImageNet-pretrained). Inner block channels 19/18/45/31/57/13, down from 64/64/128/128/256/256 |
| Sequence model | 1-layer Transformer encoder (dim 256, 4 heads, FFN 512), its linear layers factorized to rank 64; 20 time steps |
| Output | CTC, decoded to exactly 4 letters |
| Params / MACs / FLOPs | 0.72 M / 88 M / 176 M |
| Model size | fp32 2.9 MB, int8 0.8 MB |
| Test accuracy (555 images) | fp32 99.10%, int8 99.46% |

Compared with the previous model (2-layer Transformer, 70% pruned: 1.83 M params, 147 M MACs, int8 2.0 MB), this one has 61% fewer parameters and 40% fewer MACs. On the 357 images neither model was trained on, both models are 100% correct in fp32 and miss 1 image in int8.
