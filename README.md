# Speech Without Sound

**Visual speech recognition from silent video** · KFUPM ICS 471, Deep Learning<br>
Almaan Khan and Baraa Zino

Can a model recover a six-word GRID sentence from mouth movements alone? Our best system reached **27.58% word error rate** with a temporal Transformer and a decoder constrained to the GRID grammar. It recovered 20 of 200 held-out sentences exactly.

[Training notebook](train.ipynb) · [Project proposal](proposal.pdf) · [Test results](results/test_comparison.csv) · [Configuration study](results/configuration_study.csv)

## Experiment

The [Kaggle GRID subset](https://www.kaggle.com/datasets/mohamedbentalb/lipreading-dataset) contains 1,000 clips of speaker 1. We split them by command into 640 training, 160 validation and 200 test clips. **All three sets use the same speaker.** The proposal explored a broader unseen-speaker study. The results here measure performance on new clips of one speaker.

| Model | Word error rate ↓ | Exact sentence accuracy ↑ |
| --- | ---: | ---: |
| Deep MLP | 99.33% | 0% |
| CNN trained from scratch | 58.42% | 0% |
| Transfer learning with SVM | 31.33% | 7% |
| Transformer with GRID beam search | **27.58%** | **10%** |

Our model converts each frame to a 96 × 64 grayscale mouth crop, extracts spatial and temporal features, and trains with CTC loss. Validation selected two Transformer blocks, two attention heads and a hidden dimension of 256.

![Validation curves for the Transformer configurations](results/validation_curves.png)

## Try the saved model

Use Python 3.13 from the repository root. On Windows activate with `.venv\Scripts\activate`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py path/to/clip.mpg
```

Use an original 74- or 75-frame GRID clip with the dataset's framing. The CPU command loads [the trained Transformer](checkpoints/best_transformer.pt) and prints a **greedy** transcript. It needs no labels. The reported score uses the notebook's beam search, which learns the vocabulary for each word position from training alignments.

## Reproduce the comparison

1. Download and unzip the linked dataset. Place the videos at `data/s1/*.mpg` and matching alignments at `data/alignments/s1/*.align`. Alternatively set `GRID_DATA` to the directory containing `s1` and `alignments`.
2. Run `jupyter lab train.ipynb` from the repository root and run all cells in order. A CUDA GPU is recommended. The recorded experiment used a Tesla T4.
3. The notebook verifies the split and normalization against the bundled CNN checkpoints, trains the Transformer variants and MLP, fits the SVM, and writes fresh results to `runs/`. See [the original selection](results/selection.json) for the recorded configuration. Training times and scores can vary across hardware and package versions.

The original videos and alignments are distributed by the dataset provider. The two earlier CNN checkpoints are included so the final comparison can run without access to a private Kaggle notebook.
