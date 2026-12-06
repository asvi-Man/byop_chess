# From Grandmaster Transformer to Pocket Engine

**Learning, probing and distilling Chess960 knowledge**

> **Status:** proposal stage — BYOP 2026-27 (Open Track). Code and results will be added from 10 December 2026.

I am training a small transformer to judge chess positions and moves from Stockfish-labelled data. Then I test whether its knowledge survives **Chess960** (shuffled back ranks), look inside it to see what it has learned, and distill it into a tiny network that runs in pure NumPy on **one CPU core in under a second per move**.

![Project pipeline](assets/pipeline.png)

## Research questions

| # | Question | Measured by |
| --- | --- | --- |
| RQ1 | How does playing strength grow with model size (~1M / 5M / 20M parameters) and data size at small scale? | Action accuracy, puzzle accuracy, Elo |
| RQ2 | Does a model trained on standard chess play Chess960 well, and how much does fine-tuning recover? | Same metrics on held-out Chess960 positions |
| RQ3 | Which chess concepts can be read from each layer, and which squares does the model value for each piece, in standard chess vs Chess960? | Linear-probe accuracy per layer, piece-square heatmaps |
| RQ4 | How much strength survives distillation into a tiny NNUE-style CPU network? | Elo at 0.25 / 0.5 / 1 s per move |

## Method in brief

1. **Pre-training (RQ1):** a decoder-only transformer, adapted from nanoGPT and [searchless_chess](https://github.com/google-deepmind/searchless_chess), predicts the win probability after each legal move (binned, trained with cross-entropy). It plays by picking the move with the highest predicted win probability, with no search.
2. **Chess960 transfer (RQ2):** zero-shot evaluation, then fine-tuning (Chess960 only vs mixed data), plus error analysis.
3. **Looking inside (RQ3):** linear probes on every layer for 5 concepts (material, attacked pieces, check, king safety, castling rights), each compared against a randomly initialised network. Counterfactual **piece-square heatmaps**: the average change in predicted win probability when a piece is placed on each square, over thousands of real positions.
4. **Distillation (RQ4):** a 768→32→1 NNUE-style student trained on the teacher's outputs and Stockfish labels, int16-quantised, running in NumPy inside an alpha-beta search.

## Roadmap

**Mid-evaluation (23 Dec 2026)**
- [ ] Tokeniser (including Chess960 castling), data pipeline and match runner
- [ ] Baseline transformer trained; action accuracy, puzzle accuracy and Elo reported
- [ ] Labelled Chess960 set (≥ 200k positions)
- [ ] Zero-shot Chess960 transfer results

**End-evaluation (6 Jan 2027)**
- [ ] Chess960 fine-tuning and scaling sweep (RQ1, RQ2)
- [ ] Probe curves and piece-square heatmaps, standard vs Chess960 (RQ3)
- [ ] Distilled NumPy network with an Elo-versus-time plot (RQ4)
- [ ] Report and video

**Stretch**
- [ ] Gradio demo on Hugging Face Spaces: play the model in Chess960 and see its heatmaps live
- [ ] Expert iteration (self-improvement with shallow search)
- [ ] Adapting to a rule change (another python-chess variant)

## Repository layout (planned)

```
data/        download, filtering and Stockfish labelling scripts
tokenizer/   board -> token sequence (incl. Chess960 castling rights)
models/      transformer and NNUE student
train/       training scripts and configs
eval/        match runner (Elo with confidence intervals), puzzle evaluation
probing/     linear probes and piece-square heatmaps
distill/     teacher -> student distillation and quantisation
notebooks/   exploration and figures
assets/      images used in this README
```

## Data

- **ChessBench** (10M Lichess games annotated by Stockfish 16): [google-deepmind/searchless_chess](https://github.com/google-deepmind/searchless_chess)
- **Lichess Chess960 games** (CC0): [huggingface.co/datasets/Lichess/chess960-chess-games](https://huggingface.co/datasets/Lichess/chess960-chess-games)
- **Lichess open database** (puzzles, evaluations): [database.lichess.org](https://database.lichess.org/)

Stockfish is used **only offline, to label training data**; it is never part of any model or bot.

## Key references

1. Ruoss et al., [Amortized Planning with Large-Scale Transformers: A Case Study on Chess](https://arxiv.org/abs/2402.04494), NeurIPS 2024
2. McGrath et al., [Acquisition of Chess Knowledge in AlphaZero](https://arxiv.org/abs/2111.09259), PNAS 2022
3. Li et al., [Emergent World Representations](https://arxiv.org/abs/2210.13382) (Othello-GPT), ICLR 2023
4. Hinton, Vinyals, Dean, [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531), 2015
5. Nasu, *Efficiently Updatable Neural-Network-based Evaluation Functions* (NNUE), 2018

## Setup

```bash
git clone https://github.com/asvi-Man/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

## Author

**Manasvi Khare**, Department of Earth Sciences, IIT Roorkee — BYOP 2026-27
