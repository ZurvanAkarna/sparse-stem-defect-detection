# Direct detection of atomic defects from sparse STEM measurements

**WSe₂ · Microscopy Hackathon 3 · Challenge 1.25**

Can a detector locate a missing or partially occupied column using only the pixels that were measured? We compare direct physical inference and supervised graph classification with three ways to reconstruct first. All five pipelines see the same measured values within a view.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZurvanAkarna/sparse-stem-defect-detection/blob/main/colab.ipynb)

## Results on ten held-out WSe₂ images

**Graph achieved the highest location F1 at every measurement budget.** With 25% of pixels retained, Graph found 84.51% of annotated defects and Adaptive found 77.33%. Adaptive had higher precision at that budget (90.50% versus 88.83%). Adaptive estimates its parameters from the measurements and requires no labeled training images.

### Pooled defect location F1 (%)

| Pixels retained | Adaptive | Graph | Interpolation + Adaptive | FSHNet Native + Adaptive | FSHNet Half + Adaptive |
|---:|---:|---:|---:|---:|---:|
| 100% | 96.92 | **98.70** | — | — | — |
| 75% | 97.54 | **98.00** | 97.52 | 96.63 | 49.91 |
| 50% | 95.52 | **96.44** | 94.59 | 90.84 | 66.84 |
| 25% | 83.40 | **86.62** | 74.20 | 6.18 | 64.50 |
| 12.5% | 58.11 | **67.42** | 23.50 | 0.00 | 0.65 |
| 6.25% | 14.46 | **46.10** | 0.00 | 0.00 | 8.33 |

Each image contributes one complete view and five masks at each of five sparse budgets. This gives **260 views and 1,270 pipeline evaluations** across 1,530 annotated locations. At 25% retained, each method sees the same 16 measured pixels per 8 × 8 block. Dashes indicate that reconstruction was skipped on complete images.

At 25% retained, Graph led Adaptive by **3.22 F1 percentage points** (95% paired image bootstrap interval +2.01 to +4.88). All repeats of an image stay together in the bootstrap. The split holds out original images. Acquisition sequence IDs were unavailable.

![Location F1, precision, recall and matched localization error versus pixels retained](figures/performance.png)

### Which defects are missed?

At 25% retained, Adaptive matched 325 of 325 empty-column annotations across the five masks, yet missed 1,734 of 7,325 dim-column annotations. Graph matched 324 empty and 6,141 dim annotations. These counts measure how often a detector found the location. They do not measure whether it classified the occupancy correctly.

![Location F1, fit acceptance and recall by reference type for all measurement budgets](figures/recovery.png)

**How to interpret FSHNet.** FSHNet reconstructs the image and Adaptive detects defects in that reconstruction. The downstream fit check rejected 32 of 50 Half views at 75% retained. At 25% retained, Native passed all 50 checks but matched only 245 of 7,650 reference instances. Rejected views count as missed detections. Both adapters are reported at every sparse budget.

<details>
<summary>Compare full-field detections across all five sparse budgets</summary>

![Image 1 with matches, extra calls and misses across methods and budgets](figures/full-field.png)

Each row shows one measurement budget for the same field and mask replicate. Turquoise marks matches, orange marks extra calls and pink marks misses. The complete image provides visual context only. Open the [full-size figure](figures/full-field.png) to inspect individual sites.

</details>

The [executed notebook](colab.ipynb) includes additional figures and candidate annotation disagreements. All scores use the original annotations. The [benchmark revision used for this run](https://github.com/ZurvanAkarna/sparse-stem-defect-detection/tree/5837703ec730777a9ab427e46a3b6644cfffa7fd) records the inference and scoring code.

## Reproduce the benchmark

Choose **Runtime → Run all** in [colab.ipynb](colab.ipynb). The notebook clones this public repository, tests the code, runs inference and downloads **WSe2-results.zip**. Approve the Google Drive prompt to persist progress. The included graph weights avoid retraining. A GPU is optional. The first run needs internet access.

## Resume a run

Colab saves one archive per complete view under **My Drive → WSe2-benchmark → run fingerprint**. After a disconnect, select the same runtime type and run all cells again. A view is one image, retained fraction and replicate. Interrupted views restart. The script reuses completed views when Python sources, weights, asset digests, settings, device type and recorded software versions match. The final **WSe2-results.zip** is saved alongside the checkpoints.

Local runs use the checkpoints directory by default. Set WSE2_STORE to choose a different persistent folder. See [checkpoints.py](checkpoints.py).

## Run locally

Use Python 3.12 from the repository root. The following commands run the entire comparison. No account, private drive, time limit or model selection is required.

```bash
python -m pip install -r requirements.txt
python -m unittest
python main.py
```

The first run downloads the ten image–label pairs and the frozen FSHNet release. Each file is verified against [SHA-256 digests](checksums.json). Keep the cache for later runs. For offline reuse copy the populated cache directory. The project graph weights are included in [weights](weights). PyTorch can use CUDA for FSHNet. CPU works too.

Local runs also create WSe2-results.zip with tables, figures, the code revision and package versions. The larger per-site tables and packed masks remain in results/. Save prior outputs before rerunning.

## Fixed experiment

The organizers allow reproducible sampling patterns with equal measurement budgets. Every pipeline receives the same pixels. The experiment retrospectively masks PNGs. Dose savings would require a separate acquisition study.

| Split | Image IDs |
|---|---|
| Train | 4, 7, 17, 27, 34, 39, 48, 58, 59, 60, 72, 75, 77, 89, 93 |
| Calibrate | 78, 86, 96 |
| Previous development examples | 24, 25, 33, 41, 45, 50 |
| **Held-out evaluation** | **1, 9, 13, 16, 22, 29, 32, 42, 47, 51** |

All 45 image IDs in the previous archive, including unused development and additional fields, are excluded from evaluation. All 55 original image hashes are distinct. Run `python audit_split.py` to reproduce the [translation screen](overlap.csv). The screen uses block averaging, background removal, spectral clipping and maximum normalized circular cross-correlation. The highest value was 0.273 on a scale where a duplicate scores 1. This cannot exclude partial overlap, rotations or related acquisitions. Sequence identifiers were unavailable. Interpret the split as image-level only.

| Block | Retained | Pixels per block | Masks per image |
|---|---|---|---|
| 8 × 8 | 100% | 64 | 1 |
| 8 × 8 | 75%, 50%, 25%, 12.5%, 6.25% | 48, 32, 16, 8, 4 | 5 per budget |

This gives 260 views. Rank independent random values within each block, keep the first n ranks and assign ranks modulo four to disjoint channels. Seeds use 9125, data role, frame ID and replicate index (0–4). Rates are nested within each replicate. Only direct detectors run at 100%.

## Reading the outputs

The CSV column rate is the retained fraction (0.25 means 25% retained). The graph uses a single validation-F1 cutoff per budget. Expected fit failures count as rejections. Unexpected runtime or programming errors stop the run and preserve completed checkpoints for retry.

- **rejections.csv** lists rejected method views, reasons and candidate counts. Summary columns views, rejections and raw_calls show the denominator, failed views and total calls before the guard. Use tp, fp and fn for scored counts.

- `results/summary.csv` reports pooled detection F1, precision, recall, matched localization RMSE and rejection counts. Each sparse reference appears five times in pooled counts.
- `by_mask.csv` pools each replicate over images. The summary includes the mean and sample SD of those five F1 values. The intact SD is undefined.
- `by_view.csv` and `events.csv` show failures and individual matches.
- `performance.png` covers the primary sweep. The standard map, inputs, contrast and blinded review figures use replicate zero at 25% retained. The additional notebook cells generate comparisons across all sparse budgets in `additional_figures/`.

## Reading the code

| File | Role |
|---|---|
| [main.py](main.py) | Run each method on the same view. Save predictions before loading evaluation labels. |
| [inputs.py](inputs.py) and [sampling.py](sampling.py) | Verify assets, read the split, generate masks and pack channels. |
| [adaptive.py](adaptive.py) | Fit the lattice, column profiles, noise, joint amplitudes and occupancy probabilities from observations. |
| [graph.py](graph.py) | Register WSe₂ sites, compute 12 features, aggregate two neighbor shells and classify. |
| [train_graph.py](train_graph.py) | Rebuild six graph models independently of benchmark inference. |
| [interpolation.py](interpolation.py) | Gaussian normalized convolution with width 0.5 divided by the square root of coverage. |
| [fshnet.py](fshnet.py) | Import pinned definitions, verify the vectorized prior and run both adapters. |
| [evaluation.py](evaluation.py) | Match, count, pool and bootstrap by field. |
| [visualization.py](visualization.py) and [annotation_audit.py](annotation_audit.py) | Plot results and create a separate gallery for annotation review. |

### Direct physical detector

Fourier peaks locate the repeating lattice, including sites without visible peaks. Fit Gaussian profiles to overlapping columns using only observed pixels. Estimate the noise trend and conditional errors, then compare intact, dim and empty population models by BIC. Rank usable sites by defect probability. For each prefix, estimate F1 as twice the sum of its probabilities divided by the prefix length plus total probability. Choose the largest score. Zero defect mass returns no calls.

The model assumes bright periodic columns and two site families. A fitted minority population exceeding 25% in either family rejects that view. Preserve pre-guard counts in by_view.csv and the original candidate table. A rejected view contributes every reference as missed. Inspect the reason and rejection count alongside F1.

### Supervised graph

Each site has its own embedding and the average embeddings of the nearest three and next six sites. The network predicts defect presence. Its feature extractor has WSe₂-specific widths, priors and Fourier limits. The comparison includes differences in both features and supervision.

To retrain, run `python train_graph.py`. The script saves weights, feature scaling, validation scores, training history and the F1-calibrated cutoff in `trained/`. Frozen benchmark weights remain unchanged. The training fields are 4, 7, 17, 27, 34, 39, 48, 58, 59, 60, 72, 75, 77, 89 and 93. Calibration uses 78, 86 and 96. Each sparse training and validation field has two masks. Fit for 30 epochs with seed 1819, AdamW, learning rate 0.003 and positive loss weight five. These frozen models use the two-mask recipe, so scores can differ from earlier one-mask training runs.

### Reconstruction

All three reconstructions feed Adaptive. Both FSHNet adapters use the released epoch-200 weights and the same measured values. Both appear at every sparse budget. A startup check compares the vectorized prior with upstream code.

- **FSHNet Native** splits the image into four quadrants of 512 × 512 pixels. It standardizes each using observed values, assigns each measurement to a reproducible random fine-grid subpixel and balances channels locally. It restores intensity scales and stitches the four output tiles.
- **FSHNet Half** standardizes the measured field, supplies four disjoint channels on the original grid, resamples the 512 × 512 output back to the original coordinates and restores the intensity scale.

This tests an adaptation to equal measurement budgets. The original simulator uses interpolation, overlapping visits and added noise. Differences in resolution and input distribution can affect performance. Inspect rejection reasons and raw calls before attributing a failure to reconstruction.

## Scoring and annotation review

For location F1, maximize the number of one-to-one pairs within four native pixels and then minimize total matched distance. Median nearest-column distances from the full Adaptive fits on six development images ranged from 9.01 to 9.04 pixels. Four pixels stays below half the typical spacing. Ranked AP uses score-ordered matching at four pixels. Average AP over views. Matched RMSE excludes misses. The 95% intervals use 5,000 paired field resamples with all repeats grouped together. Delta columns subtract Adaptive. Ten images limit precision. Timing includes reconstruction and excludes setup and plotting.

Each field folder stores the packed mask (unpack the last axis), per-site tables and fit metadata. For rejected views, use events.csv for operational calls. Raw tables retain any predictions made before the population guard. The full-field plot uses complete images for inspection only.

At 25%, review.csv records proximity to graph and reconstruction calls, complete-field support and the number of primary budgets giving a nearby Adaptive call. Review results/review.png before opening results/review_key.csv. Record intact, dim, empty or ambiguous. The sample includes matched controls. Repeated calls on nested masks share evidence. This review never changes reference labels or scores.

The contrast plot compares fitted amplitudes on common usable sites in the dimmer family. Dim annotations are compared with unmarked sites, which may themselves contain defects. The separation statistic divides the mean gap by the square root of the average class variance. Complete-field geometry enters only after scoring.

## Sources and scope

- [EMSeek](https://huggingface.co/datasets/gary23ai/EMSeek), atomic_defects/WSe2. Blue and green components supply dim and empty reference locations. The primary metric ignores type.
- [He et al., ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/He_A_Hybrid_Frequency-Spatial_Domain_Model_for_Sparse_Image_Reconstruction_in_ICCV_2021_paper.pdf) and [pinned FSHNet code](https://github.com/icthrm/Sparse-Sampling-Reconstruction/tree/53c30f8b9fa68c03ab08edf27ea8c1310b4ced8a). Original data, source and FSHNet weights remain subject to their authors’ terms.
- [Statistical atom counting](https://pubmed.ncbi.nlm.nih.gov/23759467/), [normalized convolution](https://doi.org/10.1109/CVPR.1993.341081) and [neighborhood aggregation](https://arxiv.org/abs/1706.02216) provide methodological background.
