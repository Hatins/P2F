<h1 align="center">
  <img src="assets/logo.png" height="64" alt="Prune to Fuse (P2F)">
</h1>

<p align="center">
  <b>Multi-sensor Fusion as a Token Pruning Problem for Vision-Language Models</b><br>
  Haitian Zhang, Junzhe Zhou, Luxi Li, Mohan Liu, Lin Wang<br>
  EmPACT Lab, Nanyang Technological University<br>
  <a href="https://arxiv.org/abs/2612.25768">Paper</a> · <a href="https://empactlab.github.io/P2F/">Project Page</a> · <a href="#data-and-checkpoints">Data & Checkpoints</a>
</p>

<p align="center">
  <img src="assets/teaser.png" width="100%">
</p>

Instead of merging RGB and thermal/depth tokens position by position, **P2F** keeps both token streams and
lets them compete for a shared token budget inside the VLM. This repository contains the evaluation code, the
**SensorVQA** benchmark and pretrained weights for Qwen2.5-VL-3B, LLaVA-OneVision-7B and Qwen3-VL-8B.

## Progress

- [x] SensorVQA dataset (RGB-Thermal and RGB-Depth)
- [x] Pretrained checkpoints for all three backbones
- [x] Evaluation code
- [ ] Training code (coming soon)

## Installation

```bash
git clone https://github.com/Hatins/P2F.git && cd P2F
conda create -n p2f python=3.11 -y && conda activate p2f
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Base models are downloaded from the Hugging Face Hub on first use.

## Data and checkpoints

<table>
  <tr><th>Data</th><th>Backbone</th><th>K</th><th>RGB</th><th>Aux</th><th>Either</th><th>Mean</th><th>Checkpoint</th></tr>
  <tr><td rowspan="10" align="center"><b>RGB-Thermal</b><br><a href="https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQDN0BKoG5RZSp86ifErwow-AdipKiZvhvrQUBkiE6_I5TM?download=1">download</a></td><td rowspan="6" align="center">Qwen2.5-VL-3B</td><td align="center">N<sub>i</sub></td><td align="center">82.46</td><td align="center">70.68</td><td align="center">84.53</td><td align="center"><b>79.22</b></td><td align="center"><a href="https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQA4yG9kjogvQLy2_1mg2sTkASaSmFd3TENyYJ3EsIvmDww?download=1">download</a></td></tr>
  <tr><td align="center">128</td><td align="center">80.63</td><td align="center">69.55</td><td align="center">84.06</td><td align="center"><b>78.08</b></td><td align="center"><a href="https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQCVPQHr6bjdRqmrQ9C0OEunARe2lbo8UNLaWZjfP6AAkHk?download=1">download</a></td></tr>
  <tr><td align="center">64</td><td align="center">80.37</td><td align="center">69.17</td><td align="center">82.88</td><td align="center"><b>77.47</b></td><td align="center"><a href="https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQC2Eydu1ho8RIXKVOiP4XcDAXjLXlupuow0g-AWhEdivSE?download=1">download</a></td></tr>
  <tr><td align="center">48</td><td align="center">79.84</td><td align="center">68.42</td><td align="center">83.71</td><td align="center"><b>77.32</b></td><td align="center"><a href="https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQBuR-4PW3pMQrWNQk07UCCCAaxKZY-iwB0QJWm3jrqDLUw?download=1">download</a></td></tr>
  <tr><td align="center">32</td><td align="center">78.80</td><td align="center">68.05</td><td align="center">81.35</td><td align="center"><b>76.06</b></td><td align="center"><a href="https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQCATtQECSjWToRlUhOSMgaeAenLWtyd-7QDZgb44rl3f-s?download=1">download</a></td></tr>
  <tr><td align="center">16</td><td align="center">79.06</td><td align="center">68.05</td><td align="center">79.93</td><td align="center"><b>75.68</b></td><td align="center"><a href="https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQA_3rgYg9vZRoJbzm5SRXpUAdCj70tamwQaAcUNJhXjS4c?download=1">download</a></td></tr>
  <tr><td rowspan="2" align="center">LLaVA-OV-7B</td><td align="center">N<sub>i</sub></td><td align="center">85.60</td><td align="center">82.71</td><td align="center">87.37</td><td align="center"><b>85.23</b></td><td align="center"><a href="https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQBg6CHles2kRpMajKVfLVYkAVrxfXJnJo2LkJXpVAH_hiU?download=1">download</a></td></tr>
  <tr><td align="center">144</td><td align="center">83.25</td><td align="center">80.08</td><td align="center">86.89</td><td align="center"><b>83.41</b></td><td align="center"><a href="https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQALVec2VF7GTrXodNhnD6LtAcCowyq5B48JPmwfNVN2SX4?download=1">download</a></td></tr>
  <tr><td rowspan="2" align="center">Qwen3-VL-8B</td><td align="center">N<sub>i</sub></td><td align="center">88.74</td><td align="center">86.47</td><td align="center">91.85</td><td align="center"><b>89.02</b></td><td align="center"><a href="https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQD8U_Tu3g3yR6ZVCxoqOOVGAZwYdG_slSZO5Byq-qOipVw?download=1">download</a></td></tr>
  <tr><td align="center">48</td><td align="center">84.03</td><td align="center">83.46</td><td align="center">88.78</td><td align="center"><b>85.42</b></td><td align="center"><a href="https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQD0zv3L6I-bSZs1xpFDzS7QAdG3R9F8gHV_b9QPx7ekGzs?download=1">download</a></td></tr>
  <tr><td rowspan="8" align="center"><b>RGB-Depth</b><br><a href="https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQAFRhH9_9S1QLZsjF76_wxlAQceAxGmQuVkNHqkT5WAXXY?download=1">download</a></td><td rowspan="6" align="center">Qwen2.5-VL-3B</td><td align="center">N<sub>i</sub></td><td align="center">92.02</td><td align="center">81.98</td><td align="center">86.56</td><td align="center"><b>86.85</b></td><td align="center"><a href="https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQCKo0vFvO5VSIrEhlRbffuQAbLZ2cc5z3S5QPEaz15X5ak?download=1">download</a></td></tr>
  <tr><td align="center">128</td><td align="center">92.24</td><td align="center">78.04</td><td align="center">86.96</td><td align="center"><b>85.75</b></td><td align="center"><a href="https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQBcimC6ygCxQoq8yERdG7_pARSvAMg8m_zGa5gPxpN2tQ8?download=1">download</a></td></tr>
  <tr><td align="center">64</td><td align="center">89.14</td><td align="center">75.46</td><td align="center">84.19</td><td align="center"><b>82.93</b></td><td align="center"><a href="https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQARM68wCYCDSaTrXGghwdPdAf00hJ0ZXXfLrvUTZ84MaMs?download=1">download</a></td></tr>
  <tr><td align="center">48</td><td align="center">88.03</td><td align="center">75.55</td><td align="center">81.82</td><td align="center"><b>81.80</b></td><td align="center"><a href="https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQCcmhzcJGxqQqnJBpxW4DYjAegDvo1xFsxvkOMYwrlDAd0?download=1">download</a></td></tr>
  <tr><td align="center">32</td><td align="center">86.25</td><td align="center">75.65</td><td align="center">79.45</td><td align="center"><b>80.45</b></td><td align="center"><a href="https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQDuHJvzrTvKTZmPl8JbS3NKAavy9Rb5ZX8Urvlvc5Cq0mM?download=1">download</a></td></tr>
  <tr><td align="center">16</td><td align="center">83.59</td><td align="center">67.98</td><td align="center">75.49</td><td align="center"><b>75.69</b></td><td align="center"><a href="https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQDqR1JCswGXRZf9dc2vdc_SASQTv49k1GdmqN-aOpFsJro?download=1">download</a></td></tr>
  <tr><td rowspan="2" align="center">LLaVA-OV-7B</td><td align="center">N<sub>i</sub></td><td align="center">96.01</td><td align="center">79.10</td><td align="center">92.09</td><td align="center"><b>89.07</b></td><td align="center"><a href="https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQCGzh4Ix9Q4S6kC9xaTOjHsAaq9U1flsLmh_TSb702fo60?download=1">download</a></td></tr>
  <tr><td align="center">144</td><td align="center">92.24</td><td align="center">75.36</td><td align="center">91.30</td><td align="center"><b>86.30</b></td><td align="center"><a href="https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQDpiZdvYdFSSIvQyD_m3i0mAT6Q_WNoPEjJwE0RpCtzWak?download=1">download</a></td></tr>
</table>

Accuracy (%) on the SensorVQA test sets, grouped by the sensor each question needs; Mean is the primary metric.
K is the visual-token budget (N<sub>i</sub> = as many tokens as one sensor has). Extract the data with
`mkdir -p data && tar xf SensorVQA_<thermal|depth>.tar -C data` and put each checkpoint at
`weights/<backbone>/<file>.safetensors`, e.g. `weights/qwen2_5_vl_3b/thermal_N.safetensors`.

## Evaluation

```bash
python evaluate.py --config configs/qwen2_5_vl_3b/thermal.yaml --weights weights/qwen2_5_vl_3b/thermal_N.safetensors
```

For a fixed budget, add `pruning.budget=<K> pruning.budget_policy=fixed` (LLaVA-OneVision K = 144 uses
`configs/llava_onevision_7b/<sensor>_144.yaml` instead).

## License

Code: [Apache-2.0](LICENSE). SensorVQA annotations: CC BY-NC 4.0; images follow their source datasets.
Weights: research use only, subject to the base models' licenses.

## Citation

```bibtex
@article{zhang2026p2f,
  title   = {Prune to Fuse: Multi-sensor Fusion as a Token Pruning Problem for Vision-Language Models},
  author  = {Zhang, Haitian and Zhou, Junzhe and Li, Luxi and Liu, Mohan and Wang, Lin},
  journal = {arXiv preprint arXiv:2612.25768},
  year    = {2026}
}
```
