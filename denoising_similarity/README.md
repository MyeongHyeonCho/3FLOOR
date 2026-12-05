# Denoising step cosine heatmaps

The figures compare attention and MLP outputs between denoising steps in one policy call per benchmark task. Every panel is available as PDF, PNG and CSV. The model folders contain the full results, and this page previews the three all-layer panels.

| Model | Observation | Steps × layers | Panels | Overall cosine, steps 1 and 3 |
|---|---|---:|---:|---:|
| [π0.5 LIBERO](results/pi05/libero_spatial_task04_init0/c000/) | LIBERO Spatial task 4, init 0, C0 | 10 × 18 | 57 | 0.995880 |
| [GR00T N1.6 LIBERO](results/gr00t_n16/libero_spatial_task04_init0/c006/) | LIBERO Spatial task 4, init 0, C6 | 4 × 32 | 99 | 0.927413 |
| [Xiaomi-Robotics-1](results/xiaomi_robotics_1/robocasa24_open_single_door_init0/c000/) | RoboCasa Kitchen 24-task suite, `OpenSingleDoor`, seed 0, C0 | 5 × 36 | 111 | 0.959921 |

## All-layer previews

**π0.5** · [PDF](results/pi05/libero_spatial_task04_init0/c000/overall/attention_and_mlp.pdf) · [CSV](results/pi05/libero_spatial_task04_init0/c000/overall/attention_and_mlp.csv)

![π0.5 all-layer attention and MLP cosine heatmap](results/pi05/libero_spatial_task04_init0/c000/overall/attention_and_mlp.png)

**GR00T N1.6** · [PDF](results/gr00t_n16/libero_spatial_task04_init0/c006/overall/attention_and_mlp.pdf) · [CSV](results/gr00t_n16/libero_spatial_task04_init0/c006/overall/attention_and_mlp.csv)

![GR00T N1.6 all-layer attention and MLP cosine heatmap](results/gr00t_n16/libero_spatial_task04_init0/c006/overall/attention_and_mlp.png)

**Xiaomi-Robotics-1** · [PDF](results/xiaomi_robotics_1/robocasa24_open_single_door_init0/c000/overall/attention_and_mlp.pdf) · [CSV](results/xiaomi_robotics_1/robocasa24_open_single_door_init0/c000/overall/attention_and_mlp.csv)

![Xiaomi-Robotics-1 all-layer attention and MLP cosine heatmap](results/xiaomi_robotics_1/robocasa24_open_single_door_init0/c000/overall/attention_and_mlp.png)

## Folder layout

Each `results/<model>/<benchmark-task>/<policy-call>/` directory contains:

```text
overall/attention_and_mlp.{pdf,png,csv}
by_component/{attention,mlp}.{pdf,png,csv}
by_layer/layer_NN/{attention_and_mlp,attention,mlp}.{pdf,png,csv}
matrices.npz          Cosine matrices and component Gram matrices
manifest.json         Capture setup, tensor shapes, timesteps and provenance
figure_manifest.json  Figure settings and per-panel value ranges
index.html            Local browser index
```

## Measurement

For each step, flatten the post-projection attention output and the MLP output from each action Transformer block before the block's gate or residual addition. Within a layer, join attention then MLP. For the all-layer view, join these pairs in ascending layer order. A cell is the dot product between two steps' selected vectors divided by the product of their norms. The code sums the corresponding float64 Gram matrices before applying that denominator. Model timesteps and layer output shapes are in each manifest. The step indices on both axes are zero-based, with row 0 at the bottom.

Each capture replays one observation from a successful benchmark episode. π0.5 and GR00T were collected on an RTX 5090 in BF16. GR00T uses the N1.6 LIBERO fine-tune, with checkpoint-default K=4 for this replay and K=10 in the source episode. Xiaomi uses the official RoboCasa checkpoint in CPU BF16, with eager VLM attention and PyTorch SDPA in the action DiT. The capture manifests record hashes, checkpoint identities and action parity checks.

The plots use CoCo Style v1.6 with a 37.41 × 12.42 cm source canvas, black 1.20 pt plot borders, 24 pt Liberation Sans as the font fallback, and 300 DPI PNG. The common grayscale spans −1 to 1. The piecewise linear color scale allocates more shades to very similar vectors and the colorbar shows the mapping. The CSV files retain full precision.

## Regenerate the plots

From this folder, run the commands below. The saved NumPy arrays supply all plot data. To browse the separate HTML index, open `index.html` in a browser from the clone.

```sh
python -m pip install -r requirements.txt
python plot_heatmaps.py results/*/*/*
```
