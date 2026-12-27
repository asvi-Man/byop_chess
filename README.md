# From Grandmaster Transformer to Pocket Engine

**Learning, probing and distilling Chess960 knowledge**

> **Status:** mid-evaluation (December 2026), BYOP 2026-27, Open Track. The pipeline and baseline are complete; Chess960 fine-tuning and interpretability are next.

This project trains a small transformer to evaluate chess moves from Stockfish-labelled data (DeepMind's ChessBench). It then tests whether that knowledge transfers to **Chess960** (shuffled back ranks), examines what the model has learned internally, and distills it into a network that runs on a single CPU core.

![Project pipeline](assets/pipeline.png)

## Research questions

| # | Question |
| --- | --- |
| RQ1 | How does playing strength scale with model size (~1M / 5M / 20M parameters) and data size at small scale? |
| RQ2 | Does a model trained on standard chess play Chess960 well, and how much does fine-tuning recover? |
| RQ3 | Which chess concepts can be decoded from each layer, and which squares does the model value for each piece, in standard chess vs Chess960? |
| RQ4 | How much strength survives distillation into a small NNUE-style CPU network? |

## Notebooks

| Notebook | Contents |
| --- | --- |
| [`week1_pipeline.ipynb`](week1_pipeline.ipynb) | ChessBench data loading, tokeniser (77 position tokens, 1,968-move vocabulary, Chess960-compatible), first ~1M-parameter model, Chess960 match runner with Elo |
| [`byop-chess-transformer.ipynb`](byop-chess-transformer.ipynb) | ~5M-parameter baseline, evaluation (action accuracy, puzzles, Elo), Stockfish-labelled Chess960 dataset, zero-shot transfer |

Both run on Kaggle with a T4 GPU and internet enabled.

## Method

- **Data:** ChessBench action-value records `(FEN, move, win probability)`, annotated by Stockfish 16. Two 1.2 GB training shards (20M rows) are used for training; the ChessBench test file is used for evaluation only.
- **Tokenisation:** 77 tokens per position, following Ruoss et al. (2024). Moves map to a 1,968-move vocabulary, with castling encoded as king origin → destination so standard and Chess960 castling share IDs.
- **Model:** transformer encoder in PyTorch. The input is the position tokens plus one move token, and the output is a 32-bucket win-probability distribution trained with cross-entropy. The policy plays the move with the highest expected win probability, with no search.
- **Evaluation:** action accuracy, Lichess puzzle accuracy, and Elo from colour-swapped matches against a random bot, a greedy capture bot and Stockfish at depth 1.
- **Chess960 data:** games from random Chess960 starts, labelled by Stockfish 16 (Chess960 mode, depth 8). 96 of the 960 starting setups are held out for evaluation.

## Mid-evaluation results

Baseline: 5.28M parameters (6 layers, 256-dim, 8 heads), trained for 60 minutes on a Kaggle T4 (9,025 steps, ~9.2M examples).

![Training curve](results/loss_curve.png)

| Metric | Standard chess | Chess960 (zero-shot) |
| --- | --- | --- |
| Test loss | 2.430 | 2.396* |
| Puzzle accuracy (1,000 puzzles) | 0.9% | – |
| Score vs random bot (50 games) | 0.47 (1W 45D 4L) | 0.44 (2W 40D 8L) |
| Score vs greedy bot (50 games) | 0.47 (0W 47D 3L) | 0.48 (0W 48D 2L) |
| Score vs Stockfish depth 1 (50 games) | 0.02 (0W 2D 48L) | 0.02 (0W 2D 48L) |

\*The two test sets have different position distributions, so their losses are not directly comparable.

![Standard chess vs Chess960](results/transfer_gap.png)

**Findings so far**

- The model learns to evaluate positions: loss falls from ~3.58 (close to ln 32 ≈ 3.47, uniform guessing) to ~2.46, and test loss tracks training loss.
- It does not yet discriminate between moves: it draws with a random bot and solves under 1% of puzzles. The 20M training rows come from 19.57M distinct positions, so the model saw roughly one move per position and had little signal to compare moves within a position.
- Playing strength is similar in standard chess and Chess960, so a meaningful transfer gap cannot be measured until the baseline is stronger.

**Known issue:** the current action-accuracy metric compares win-probability buckets and counts any move in the same bucket as the best move as correct. This inflates it (98.5% reported on standard chess), so it is not reported above. It is being replaced by exact comparison against raw win probabilities.

## Next steps

- [ ] Fix the action-accuracy metric
- [ ] Retrain the baseline on data grouped by position (all legal moves per position), for longer
- [ ] Re-run the zero-shot Chess960 evaluation with the stronger baseline
- [ ] Fine-tune on the Chess960 dataset (Chess960 only vs mixed data)
- [ ] Linear probes and piece-square heatmaps (RQ3)
- [ ] Scaling comparison (RQ1)
- [ ] Distillation (RQ4), if time allows

## Repository layout

```
week1_pipeline.ipynb          week 1: data pipeline, tokeniser, first model, match runner
byop-chess-transformer.ipynb  week 2: baseline, evaluation, Chess960 dataset, zero-shot transfer
assets/                       images used in this README
results/                      figures and results_midterm.json
data/        download and labelling scripts (planned)
models/      model definitions (planned)
```

## Data

- **ChessBench:** [google-deepmind/searchless_chess](https://github.com/google-deepmind/searchless_chess)
- **Lichess puzzles:** distributed with ChessBench (`puzzles.csv`)
- **Chess960 dataset:** generated in `byop-chess-transformer.ipynb` (Stockfish 16, depth 8)

Stockfish is used only offline, to label data and as a baseline opponent. It is never part of the model.

## References

1. Ruoss et al., [Amortized Planning with Large-Scale Transformers: A Case Study on Chess](https://arxiv.org/abs/2402.04494), NeurIPS 2024
2. McGrath et al., [Acquisition of Chess Knowledge in AlphaZero](https://arxiv.org/abs/2111.09259), PNAS 2022
3. Li et al., [Emergent World Representations](https://arxiv.org/abs/2210.13382), ICLR 2023
4. Hinton, Vinyals, Dean, [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531), 2015
5. Nasu, *Efficiently Updatable Neural-Network-based Evaluation Functions* (NNUE), 2018

## Author

**Manasvi Khare**, Department of Earth Sciences, IIT Roorkee. BYOP 2026-27.
