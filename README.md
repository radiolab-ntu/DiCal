# DiCal on MMLU

Official implementation of TMLR paper [DiCal: Disagreement-Informed Confidence Calibration for Post-Trained LLMs](https://openreview.net/forum?id=3VNodZn5bd&referrer=%5BAuthor%20Console%5D(%2Fgroup%3Fid%3DTMLR%2FAuthors%23your-submissions)). It compares the pretrained and post-trained checkpoints of the same backbone. [MMLU](https://huggingface.co/datasets/cais/mmlu) · [Base checkpoint](https://huggingface.co/Qwen/Qwen3.5-9B-Base) · [Post-trained checkpoint](https://huggingface.co/Qwen/Qwen3.5-9B)

## Run

Use Python 3.12 and CUDA-enabled PyTorch on a BF16-capable GPU. From this directory, run

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The script downloads MMLU and the two checkpoints, loads one model at a time, and prints accuracy, AIECE, ECE and MCE for Vanilla and DiCal. The default inference batch size is 16. Lower it with `--batch-size 1` if GPU memory is limited.

## Experiment

The zero-shot prompt preserves MMLU's original A/B/C/D order. The base checkpoint reads a plain prompt. The post-trained checkpoint uses its chat template with thinking disabled. Both score the four answer letters at the final prompt token.

The default split uses seed 2 and all 14,042 rows of `cais/mmlu` (`all`, `test`). DiCal selects the change-point layer and fits two temperatures on 4,212 questions using logits alone. The remaining 9,830 questions supply the held-out metrics, using 10 equal-width confidence bins. Use `--seed` to change the calibration split.

## Code layout

```text
reproduce.py          Run inference, calibration and evaluation
extract_logits.py     Optional GPU entry point for saving logits
dical/
  data.py             Load MMLU and format questions
  inference.py        Extract layerwise logits from both checkpoints
  calibration.py      Select the layer and fit agreement/disagreement temperatures
  evaluation.py       Split examples and compute held-out metrics
```

To reuse your own model outputs across calibration splits, run

```sh
python extract_logits.py --output outputs/mmlu_logits.npz
python reproduce.py --logits outputs/mmlu_logits.npz --seed 2
```
