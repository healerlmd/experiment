# Reference implementation attribution

This adaptation follows the stratified attention and contextual relative
position encoding in Stratified Transformer for 3D Point Cloud Segmentation,
Lai et al., CVPR 2022.

Reference repository https://github.com/JIA-Lab-research/Stratified-Transformer

Reference commit 140783d3d8e93a27a8724c69fd952fac0645be4d

Reference file model/stratified_transformer.py

The implementation here replaces the original pointops2 CUDA operations with
PyTorch, uses deterministic metric-center grid representatives instead of FPS,
and adapts attention to C5 sparse voxel features with small residual scales.
It does not include the reference segmentation model or its pretrained weights.

The reference repository provides the following license in LICENSE.md.

MIT License

Copyright (c) 2022 DV Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
