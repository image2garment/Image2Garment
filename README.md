# Image2Garment

[Project page](https://image2garment.github.io/) · [Paper](https://arxiv.org/abs/2601.09658) ·
[Datasets and models](https://huggingface.co/image2garment/Image2Garment)

Code for **Image2Garment: Simulation-Ready Garment Generation from a Single Image** (3DV 2027).

| Folder | Component | Data | Reproduces |
|---|---|---|---|
| [`fabric_estimation/`](fabric_estimation) | Garment image → dominant material, structure, fabric family (fine-tuned Qwen3.5-9B) | I2G-Attributes | Table 1 |
| [`physics_estimation/`](physics_estimation) | Fabric attributes → 18 simulator parameters (TabPFN-2.5) | I2G-Mechanics | Tables 5 and 6, NMAE of Tables 3 and 4 |
| [`simulation/`](simulation) | Cloth simulation in Marvelous Designer, and scoring of the simulations | I2G-Dynamics | CD and IoU of Tables 3 and 4, geometry adaptation (Section 4.3) |

Each folder has its own README.

## Datasets and models

The datasets and model weights are on Hugging Face, not in this repository.
[`image2garment/Image2Garment`](https://huggingface.co/image2garment/Image2Garment) gives an overview.

| | Content |
|---|---|
| [I2G-Attributes](https://huggingface.co/datasets/image2garment/I2G-Attributes) | fabric labels of retail garments (CSV, no images) |
| [I2G-Mechanics](https://huggingface.co/datasets/image2garment/I2G-Mechanics) | 1,361 fabrics with 18 simulator parameters |
| [I2G-Dynamics](https://huggingface.co/datasets/image2garment/I2G-Dynamics) | 40 garments with sewing patterns and materials |
| [I2G-GarmentParticles](https://huggingface.co/image2garment/I2G-GarmentParticles) | model: garment image → sewing pattern |
| [I2G-Attributes-Qwen3.5-9B](https://huggingface.co/image2garment/I2G-Attributes-Qwen3.5-9B) | model: garment image → fabric attributes |
| [I2G-Mechanics-TabPFN](https://huggingface.co/image2garment/I2G-Mechanics-TabPFN) | model: fabric attributes → 18 simulator parameters |

Request access on each page you need, then log in with `hf auth login`.

## Setup

Python 3.11+, for `fabric_estimation/` and `physics_estimation/`:

```bash
pip install -r requirements.txt
```

`simulation/` has its own requirements: the scoring runs inside Blender, and
[`simulation/marvelous_designer/`](simulation/marvelous_designer) needs Windows and Marvelous Designer.

## Image to physics parameters

Run everything from the repository root. The model expects crops of the target garment.

```bash
hf download image2garment/I2G-Attributes-Qwen3.5-9B --local-dir ckpt/i2g_attributes
hf download image2garment/I2G-Mechanics-TabPFN tabpfn_mechanics.pkl --local-dir physics_estimation/weights

python fabric_estimation/prepare_input.py --images crops/ --output out/input.json
python fabric_estimation/predict_attributes.py --adapter ckpt/i2g_attributes \
    --data out/input.json --image-folder crops/ --output out/predictions.jsonl
python physics_estimation/garments/predict_physics.py \
    --input out/predictions.jsonl --output out/physics.csv
```

For the sewing pattern, follow the instructions on the
[I2G-GarmentParticles](https://huggingface.co/image2garment/I2G-GarmentParticles) page.

## Access and contact

Access to the datasets and models on Hugging Face is approved manually, for academic research only.
Please include your name, institution and intended use in the request.

For questions about access, licensing or the data, email selimcan@stanford.edu.
Please include **[Image2Garment]** in the subject line of all access and licensing emails.
In the email body, include your name, institutional affiliation and intended use.

## Citation

```bibtex
@article{can2026image2garment,
  title   = {Image2Garment: Simulation-ready Garment Generation from a Single Image},
  author  = {Can, Selim Emir and Ackermann, Jan and Nakayama, Kiyohiro and Liu, Ruofan and Wu, Tong and
             Zheng, Yang and Bertiche, Hugo and Chai, Menglei and Beeler, Thabo and Wetzstein, Gordon},
  journal = {arXiv preprint arXiv:2601.09658},
  year    = {2026}
}
```

## Acknowledgements

We would like to thank LVMH for partial support of this work. We acknowledge support from Kiyohiro Nakayama's NSF
Graduate Research Fellowship and from JST ASPIRE under Grant No. JPMJAP2404. Finally, we thank Stanford's Marlowe
cluster for providing GPU resources for training and evaluation.

## License

**Commercial use is not permitted.** The code is under the [PolyForm Noncommercial License 1.0.0](LICENSE). The datasets
and model weights are for non-commercial research use only; see [LICENSE-DATA.md](LICENSE-DATA.md).
