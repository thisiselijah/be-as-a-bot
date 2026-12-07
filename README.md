# captcha-solver and auto selector for tixcraft

## Installation

擴充功能的安裝方式請見 [`extension/README.md`](extension/README.md)。

## Model for OCR

ResNet-18 + Transformer encoder + CTC, with 70% of the channels inside the ResNet-18 blocks removed by Network Slimming.

| Item | Details |
|---|---|
| Input | Grayscale, 1×64×160 |
| Backbone | ResNet-18 conv1–layer3 (ImageNet-pretrained). Inner block channels 37/33/48/30/72/49, down from 64/64/128/128/256/256 |
| Sequence model | 2-layer Transformer encoder (dim 256, 4 heads, FFN 512), 20 time steps |
| Output | CTC, decoded to exactly 4 letters |
| Params / MACs / FLOPs | 1.83 M / 147 M / 295 M |
| Test accuracy (594 images) | fp32 99.16%, int8 98.82% |
