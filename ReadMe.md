# Watching Neurons Blink: active neuron segmentation in two-photon calcium imaging

CSE553 course project. We take two-photon calcium-imaging videos of mouse cortex, draw an outline (an ROI) around every neuron, and extract each neuron's activity trace. We compare a summary-image U-Net, two ways of adding temporal information to it, a 3D CNN on the raw video, and the standard tool Suite2p, all on the same recordings and scored with the same rule.

**Main finding.** STFormer is a space-time transformer added on top of a frozen summary-image U-Net. It is the only model that beats the U-Net (`summary_only`) on all three evaluation splits. The gain is real but small, and on the lab never seen in training the 3D CNN and Suite2p still score higher. The rest of this README explains what that means.

---

## Contents of this repository

| File | What it contains |
|---|---|
| `neuro-mamba-unet-v5.ipynb` | **v5 run.** Full pipeline: data loading, preprocessing, split, three models (`summary_only`, `summary_temporal`, `stcnn3d`), training on 2 × T4 GPUs, post-processing selection, Neurofinder evaluation, active/silent analysis, activity traces. `summary_temporal` is the per-pixel state-space (S4D) temporal model. |
| `neuro-strformer.ipynb` | **v6 run.** The same pipeline and settings, with a fourth model, **STFormer** (`stformer`). All four models are retrained here in one run, so this notebook gives the main like-for-like comparison. It also computes the "temporal ceiling" analysis. |
| `neuro-suite2p-v2.ipynb` | **Suite2p baseline.** Runs Suite2p 1.1.0 with default settings on all 19 labelled Neurofinder recordings and scores them with a byte-identical copy of the main notebooks' scoring code (the notebook checks the SHA-256). It downloads the labelled series 03/04 recordings that our Kaggle copy lacks, reports results per recording, per lab and per split, and adds a fairness check: a threshold chosen on validation, and an oracle count-matched variant. |

Each model notebook is self-contained. Its Part I cells write a small Python package (`nfseg/`) with `%%writefile`, one module per cell (config, data, augmentation, models, training, evaluation, plotting). Part II runs the experiment. Everything is configured in one cell (II.0), and all outputs go to `/kaggle/working/outputs/`: figures (PNG + EPS), CSV tables, predicted ROIs in Neurofinder JSON format, activity traces, checkpoints and logs.

---

## 1. The problem

In two-photon calcium imaging, a neuron brightens for about a second when it fires (a calcium *transient*). A recording is a 512 × 512 video with 1,800 to 8,000 frames. To analyse it, every neuron must first be outlined. Doing this by hand is slow and different annotators draw different outlines.

Most learned methods do not read the video itself. They collapse it into a few **summary images** (mean, maximum, correlation) and segment those with a 2D network. That is fast, but it throws away timing: a neuron that fires only a few times can be invisible in the mean image. Our starting hypothesis was that a model that also reads *when and how* each pixel lights up should find neurons that summary images miss.

## 2. Data

We use the **Neurofinder** benchmark. Our copy had 25 recordings, 16 of them labelled: 12 from lab (series) 00, 2 from series 01 and 2 from series 02. Series 03 and 04 had only unlabelled `.test` releases, so the learned models are not trained or scored on them. The Suite2p notebook downloads their labelled versions and scores Suite2p on all 19 labelled recordings, but only the 16 recordings shared with the models are used in the comparison below.

### Train / validation / test split

The split is deterministic (seed 2026) and identical for every model and both runs.

| Split | Recordings | Neurons | Labs | Used for |
|---|---|---|---|---|
| Train | 8 | 2,894 | 00, 02 | fitting the weights |
| Validation | 3 (00.03, 00.05, 00.07) | 1,218 | 00 | early stopping, picking the checkpoint, picking post-processing |
| **Test, seen labs** (`test_seen`) | 3 (00.04, 00.10, 02.00) | 1,057 | 00, 02 | final score only |
| **Test, unseen lab** (`test_unseen`) | 2 (01.00, 01.01) | 695 | 01 | final score only |

**Both test sets are held out.** No test recording is ever used for training or for any choice. The difference is the lab:

* **`test_seen`**: new recordings from labs that *do* have other recordings in the training set. Same microscope and preparation, different recording session. This measures ordinary generalisation.
* **`test_unseen`**: recordings from a lab (series 01) that has *no* recording in training at all. Different microscope, preparation and neuron size. This measures generalisation under domain shift. Series 01 is the only lab that could be held out with labels while still training on more than one lab. Its neurons are also larger: median diameter 15.7 px, against 9.2 px (series 00) and 10.7 px (series 02).

### Active and silent neurons

We call a labelled neuron **active** if its mean z-scored trace goes above 2 at least once, and **silent** otherwise. Only 22 to 32% of labelled neurons are active (train 663/2,894, validation 386/1,218, test_seen 237/1,057, test_unseen 163/695). A silent neuron does nothing in the video, so no temporal model can find it from its activity. This turns out to limit how much any temporal model can help.

### Preprocessing

* Each video is averaged into exactly **1,024 time bins** and z-scored per pixel (the std is floored at its 5th percentile, z-scores clipped to [−5, 25]).
* Three **summary images**: mean image, maximum projection, and local-correlation image (each pixel's mean correlation with its 8 neighbours). Each is percentile-normalised (1st to 99.5th) to [0, 1].
* **Target**: binary mask of all labelled neurons, with 1-pixel gaps between touching neurons so the watershed can split them.

## 3. Models

All learned models share the same **2D U-Net** (depth 4, 32 to 512 channels, GroupNorm, 7.24 M parameters).

| Model | Input | Idea |
|---|---|---|
| `summary_only` | 3 summary images | Baseline and ablation control. A U-Net on summary images, as in UNet2DS (Klibisz et al., 2017). |
| `summary_temporal` (v5) | summary images + each pixel's full 1,024-bin trace | A small per-pixel **S4D state-space** encoder (2 bidirectional layers, 31.9 k parameters) reads every pixel's trace plus its 3×3 and 7×7 neighbourhood means. Its 32 features scale the U-Net's last decoder layer through a gate that starts at "no change". Trained in 3 stages: encoder pre-training, gate warm-up, joint fine-tuning. |
| **STFormer** (v6) | summary images + 64 "event frames" | The trained `summary_only` U-Net is **frozen**. A space-time transformer adds a residual to its output, and that residual starts at exactly zero. See below. |
| `stcnn3d` | 64-bin video only | 3D convolutions over space and time, then the U-Net. In the spirit of STNeuroNet (Soltanian-Zadeh et al., 2019), not the authors' code. |
| Suite2p 1.1.0 | raw video | Classical, unsupervised. Default detector (`sparsery`), registration, 12 px diameter, per-lab frame rate and indicator decay time, built-in classifier at P(cell) > 0.5. Nothing tuned on labels. |

### How STFormer works and why it is built this way

Earlier runs of `summary_temporal` found more **active** neurons but lost **silent** ones. Fine-tuning the U-Net together with the temporal branch let it trade one for the other, and because about three quarters of neurons are silent, that trade cancelled the gain. STFormer is designed around that failure:

1. **Frozen spatial prior + zero-initialised residual.** `logit = U-Net(summary) + R(temporal features, U-Net logit, summary)`. The U-Net is frozen and the last layer of the residual head `R` starts at zero, so at epoch 0 the model *is* `summary_only` (both score 0.660 validation F1). It can only change a prediction where the temporal features give evidence. This is the "zero convolution on a frozen network" idea of ControlNet (Zhang et al., 2023).
2. **Event frames.** The 1,024-bin video is cut into 64 segments. Each segment keeps two frames: the peak of a 3-bin moving average (where a transient is brightest) and the mean. A long recording becomes a short sequence of images in which a firing neuron shows up as a bright filled disk. This is similar to segment sampling in Temporal Segment Networks (Wang et al., 2016) and to the SNR frames of SUNS (Bao et al., 2021).
3. **Divided space-time attention.** The frames are cut into 4×4-pixel tokens (d = 96). Four transformer blocks first attend over **time** (the 64 segments of each location, as in TimeSformer, Bertasius et al., 2021), then over **space** inside 8×8-token windows of each segment, shifted every other block as in Swin (Liu et al., 2021). The space attention can tell the shape of a soma from dendrites or neuropil haze, which a per-pixel model cannot see.
4. **Time as a set.** When a neuron fires does not matter, only whether and how often it does. Segments therefore get no position embedding and are pooled with learned attention queries plus a max (as in the Set Transformer, Lee et al., 2019). As a result, randomly dropping 25% of segments during training is an exact augmentation.
5. **Auxiliary head.** A small head predicts the active-neuron map from the temporal features alone. It is used only as a training signal.

Only 0.56 M parameters are trained.

## 4. Training setup

Common to all learned models:

* **Loss:** 0.5 × BCE (positive weight 2.0) + 0.5 × soft Dice, on valid pixels only. Temporal models add 0.5 × the active-head BCE (positive weight 3.0).
* **Optimizer:** AdamW, a separate learning rate per module, no weight decay on biases and norms, gradient clipping at 1.0, mixed precision.
* **Schedule:** linear warm-up, then cosine decay to 1% of the base learning rate.
* **Batches:** 512 random 256 × 256 crops per epoch (70% centred on a neuron), 4 per GPU on 2 × T4 (DistributedDataParallel).
* **Early stopping:** after every epoch, predict the 3 full validation recordings. The score is the best Neurofinder F1 over thresholds 0.4/0.5/0.6. Keep the best checkpoint and stop after *patience* epochs without improvement.

| Model / stage | Max epochs | Patience | Learning rate | Weight decay | Warm-up |
|---|---|---|---|---|---|
| `summary_only` | 50 | 30 | 1e-3 | 1e-4 | 3 epochs |
| `stcnn3d` | 50 | 30 | 3e-4 | 1e-3 | 3 epochs |
| STFormer | 40 | 12 | 3e-4 (U-Net: 0, frozen) | 0.05 | 2 epochs |
| `summary_temporal` 1: encoder pre-training | 14 | 4 | 2e-3 | 1e-4 | 1 epoch |
| `summary_temporal` 2: gate warm-up | 5 | 3 | 1e-3 | 1e-4 | none |
| `summary_temporal` 3: joint fine-tuning (128 × 128 crops) | 20 | 10 | U-Net 5e-5, others 3e-4 | 1e-4 | none |

**Augmentation** (the same transform is applied to the image, temporal input and label):

* all 8 flips and 90° rotations;
* random affine with probability 0.5: rotation ±30°, scale 0.85 to 1.15, shear ±5°;
* elastic deformation with probability 0.3 (5 × 5 grid, up to 4 px);
* intensity jitter with probability 0.8: gamma 0.8 to 1.25, gain 0.8 to 1.2, bias ±0.1, noise σ 0.05;
* model-specific: STFormer drops 25% of segments, and `stcnn3d` sees a random half of the recording with probability 0.5.

**Inference and post-processing.** We predict full frames with 8-fold flip and rotation test-time augmentation. The probability map is thresholded and split into neurons by marker-controlled watershed. The threshold, the watershed seed spacing and the minimum ROI area are chosen per model **on validation only**, then applied unchanged to both test sets.

**Scoring.** We use the **Neurofinder rule**: each true neuron is matched to the nearest unmatched predicted ROI whose centre is within 5 px. From the matches we compute precision, recall and F1, plus *inclusion* and *exclusion* for shape. Our implementation agrees exactly with the official `neurofinder` package on every recording.

## 5. Results

The two notebooks are **separate training runs**, and each trains its own `summary_only`. Compare models only within a run. The v6 run is the main comparison because all four learned models were trained together in it.

### Main comparison (v6 run + Suite2p)

Neurofinder F1, mean ± s.d. over recordings (precision / recall in brackets):

| Model | Validation | Test, seen labs | Test, unseen lab |
|---|---|---|---|
| `summary_only` | 0.663 ± 0.029 (0.714 / 0.629) | 0.684 ± 0.033 (0.685 / 0.718) | 0.551 ± 0.024 (0.770 / 0.429) |
| `summary_temporal` (S4D) | 0.668 ± 0.023 (0.721 / 0.631) | 0.680 ± 0.045 (0.714 / 0.687) | 0.526 ± 0.034 (0.890 / 0.374) |
| `stcnn3d` | 0.573 ± 0.019 (0.633 / 0.527) | 0.514 ± 0.073 (0.574 / 0.559) | 0.591 ± 0.011 (0.752 / 0.504) |
| **STFormer** | **0.677 ± 0.020** (0.751 / 0.628) | **0.691 ± 0.049** (0.708 / 0.702) | 0.566 ± 0.027 (0.922 / 0.409) |
| Suite2p (default, unsupervised) | 0.296 ± 0.121 (0.434 / 0.251) | 0.329 ± 0.227 (0.380 / 0.350) | **0.627 ± 0.055** (0.898 / 0.489) |

![F1 per split](figures/fig_f1_per_split.png)

### v5 run

| Model | Validation | Test, seen labs | Test, unseen lab |
|---|---|---|---|
| `summary_only` | 0.660 ± 0.030 | 0.668 ± 0.040 | 0.549 ± 0.032 |
| `summary_temporal` (S4D) | **0.672 ± 0.022** | **0.681 ± 0.051** | 0.509 ± 0.013 |
| `stcnn3d` | 0.569 ± 0.026 | 0.531 ± 0.075 | **0.558 ± 0.014** |

In v5 the S4D model beat its own `summary_only` on validation and the seen-lab test but lost 0.040 F1 on the unseen lab. In the v6 replication, its gains on validation and the seen-lab test mostly disappeared.

### What the numbers say

* **STFormer is the only model that improves on `summary_only` on all three splits**: +0.014 (validation), +0.007 (test_seen), +0.015 (test_unseen) F1, paired per recording.
* **The gains are small.** On test_seen the paired difference is +0.007 ± 0.019, smaller than the spread between recordings. With 3 and 2 test recordings and one seed, this is "at least as good, with a consistent direction", not a significant win.
* **On the unseen lab, STFormer is not the best.** `stcnn3d` (0.591) and Suite2p (0.627) find more neurons there. All summary-image models outline only about half of each (larger) series-01 neuron (inclusion about 0.49), so the lab's different neuron size hurts them.
* **Suite2p** fails on series 00 (mean F1 0.236 over 12 recordings), whose labels include many silent, anatomically drawn cells that an activity-based tool cannot find. It does well on series 01 (0.627) and 02 (0.605). On the extra labs it scores 0.173 (series 03) and 0.314 (series 04).
* **The Suite2p numbers are not an artefact of its default threshold.** The Suite2p notebook re-scores the same ROIs two more ways:

| Suite2p variant | Validation | Test, seen labs | Test, unseen lab |
|---|---|---|---|
| Default, P(cell) > 0.5 (headline) | 0.296 ± 0.121 | 0.329 ± 0.227 | 0.627 ± 0.055 |
| Threshold chosen on validation (t = 0.10) | 0.319 ± 0.087 | 0.305 ± 0.166 | 0.633 ± 0.014 |
| Count-matched: keep the N most confident ROIs, N = true neuron count (oracle) | 0.246 ± 0.131 | 0.302 ± 0.219 | 0.644 ± 0.010 |

The ranking against the learned models does not change on any split.

### Where the gain comes from: active vs silent neurons

![Active vs silent](figures/fig_active_silent.png)

* On **active** neurons, STFormer has the best F1 on every split. On the unseen lab it scores 0.790 against `summary_only`'s 0.630, mostly from precision (0.566 → 0.836): it removes detections that look like neurons in the summary images but never behave like one.
* On **silent** neurons every temporal model loses some recall. STFormer loses the least (unseen lab: 0.305 vs 0.342 for `summary_only` and 0.276 for `summary_temporal`). This is the effect of freezing the U-Net.

![Paired differences](figures/fig_paired_delta.png)

### How much could any temporal model add?

Silent neurons are 79 to 93% of `summary_only`'s misses. If `summary_only` had also found *every* active neuron it missed, its pooled F1 would rise by only 0.055 (validation), 0.015 (test_seen) and 0.060 (test_unseen). STFormer captures about a quarter of that ceiling on every split. On this benchmark the room for a temporal model is small, whatever its architecture.

### Precision–recall behaviour and training curves

![Precision vs recall](figures/fig_precision_recall.png)

On the unseen lab all learned models sit at high precision and low recall: they trust what they find but find fewer cells.

![Training curves](figures/fig_training_curves.png)

`summary_only` peaks at epoch 21 and then plateaus. STFormer starts from exactly that model (epoch 0 = 0.660) and climbs to 0.677 at epoch 14. Early stopping ends it at epoch 26. Training time on 2 × T4: `summary_only` 17 min, STFormer 79 min, `summary_temporal` 200 min (plus 24 min pre-training), `stcnn3d` 94 min.

## 6. Limitations

* Small test sets (3 + 2 recordings) and one seed per model.
* Most errors are silent neurons, which no temporal model can find.
* Summary-image models do not handle the larger neurons of the unseen lab well.
* Suite2p ran with its default 12 px cell diameter (a validation-chosen threshold changed little; per-lab diameter tuning was not tried). `stcnn3d` is a re-implementation, not STNeuroNet itself. The S4D backend was used instead of Mamba.
* We use the original Neurofinder training labels and the 5 px centroid rule, so our numbers are not directly comparable with papers that use re-annotated labels or IoU matching.

## 7. Running the notebooks

1. On Kaggle: **Accelerator → GPU T4 × 2**, **Internet on**, and add the Neurofinder dataset as input. The loader searches `/kaggle/input` for `neurofinder.XX.YY/images/*.tiff` and `regions/regions.json`.
2. Run once with `smoke_test=True` in cell II.0 (about 10 minutes) to check the pipeline. Then set it to `False` and use **Save & Run All** (the full run takes several hours).
3. Run the Suite2p notebook separately on the same dataset. It runs on GPU or CPU.

## References

* Neurofinder benchmark, CodeNeuro: http://neurofinder.codeneuro.org
* O. Ronneberger et al., "U-Net," MICCAI 2015.
* A. Klibisz et al., "Fast, simple calcium imaging segmentation with fully convolutional networks," DLMIA 2017.
* S. Soltanian-Zadeh et al., "Fast and robust active neuron segmentation in two-photon calcium imaging using spatiotemporal deep learning," PNAS 2019.
* Y. Bao et al., "Segmentation of neurons from fluorescence calcium recordings beyond real time," Nature Machine Intelligence 2021.
* M. Pachitariu et al., "Suite2p: beyond 10,000 neurons with standard two-photon microscopy," bioRxiv 2017.
* A. Gu et al., "On the parameterization and initialization of diagonal state space models" (S4D), NeurIPS 2022.
* G. Bertasius et al., "Is space-time attention all you need for video understanding?" (TimeSformer), ICML 2021.
* Z. Liu et al., "Swin Transformer," ICCV 2021.
* J. Lee et al., "Set Transformer," ICML 2019.
* L. Zhang et al., "Adding conditional control to text-to-image diffusion models" (ControlNet), ICCV 2023.
* L. Wang et al., "Temporal segment networks," ECCV 2016.
