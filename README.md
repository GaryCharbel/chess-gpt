# chess-gpt

[![Status: in planning](https://img.shields.io/badge/status-in%20planning-3b6fd4)](#roadmap)
[![PyTorch · from scratch](https://img.shields.io/badge/PyTorch-from%20scratch-1f2430)](#how-it-will-work)
[![Runs in the browser](https://img.shields.io/badge/demo-runs%20in%20the%20browser-3b6fd4)](#what-it-will-do)
[![License: MIT](https://img.shields.io/badge/license-MIT-9aa3b2)](LICENSE)

A transformer, written from scratch in PyTorch, that learns to play chess by reading the moves of human games. Nobody tells it the rules. It is given millions of games as plain move lists (`e2e4 e7e5 g1f3 ...`) and one job: predict the next move. Whatever it knows about pins, checks and where the pieces stand, it has to work out from that.

**In planning: nothing to run yet.** The design is finished and the build is split into five steps. This page describes what is being built; the numbers and the playable demo arrive as each step lands. The [wiki](https://github.com/GaryCharbel/chess-gpt/wiki) explains every part in detail.

## What it will do

| | Part | What it is |
|---|---|---|
| 1 | **Learn from human games** | About 1.5 million games from the public [Lichess database](https://database.lichess.org/), between players rated 1800 and above, turned into move tokens |
| 2 | **A model built by hand** | A decoder-only transformer of about 26 million parameters: attention, MLP blocks, residual stream and training loop all written out, with no model library underneath |
| 3 | **Measured, not claimed** | How often its first choice is a legal move with no rule checking, how often it matches the human, and match results against a random mover and against Stockfish at fixed skill levels |
| 4 | **Playable in your browser** | The trained model exported to ONNX and run on your own machine by a static page: no server, nothing sent anywhere |
| 5 | **A look inside** | A linear probe on the model's activations, to test whether it built an internal picture of the board from move text alone |

## Why chess

Most from-scratch language models are trained on text, where the only test of the result is whether the output looks plausible. Chess gives the same kind of model a task with a referee:

- **Every prediction is checkable.** A move is legal or it is not. The model is never shown the rules, so its legal-move rate measures what it worked out for itself.
- **Strength has a scale.** Games against an engine at fixed settings give numbers that mean something.
- **There is a hidden state to look for.** The board is never in the input, only the moves. If the board can be read back out of the activations, the model built it.

## How it will work

```mermaid
flowchart LR
    A[Lichess dump<br/>PGN, compressed] --> B[Filter<br/>1800+, no bullet]
    B --> C[Tokenizer<br/>one token per move]
    C --> D[(Dataset<br/>train / val / test)]
    D --> E[Training<br/>next-move prediction]
    E --> F[Checkpoint]
    F --> G[Evaluation<br/>legal rate, accuracy,<br/>matches vs Stockfish]
    F --> H[ONNX export<br/>8-bit weights]
    H --> I[Browser demo<br/>static page]
    F --> J[Linear probe<br/>board state]
```

- **Tokenizer.** One token per move in UCI form (`e2e4`, `e7e8q`). The vocabulary is not learned: it is every move a piece could make by geometry, 1,968 moves plus three special tokens. The same list is used in Python and in the browser.
- **Data pipeline.** The monthly dump is streamed and filtered on game headers before any move is parsed, so only part of the file is ever downloaded. One game in a hundred is held out for testing and one for validation.
- **Model.** Token and position embeddings, eight pre-norm blocks of causal self-attention and an MLP, and an output layer tied to the token embedding. Width 512, eight heads, a context of 256 moves. Attention is written twice: by hand, to show the mathematics, and with PyTorch's fused kernel for speed, with a test that the two agree.
- **Training.** Next-move cross-entropy over every position of every game, AdamW, warmup then cosine decay, gradient clipping and mixed precision, sized for one 8 GB GPU and one overnight run. Checkpoints are written atomically and a run can resume.
- **Evaluation.** Predictions are scored on held-out games with no masking. For matches, illegal moves are masked and the model plays its top choice, with no search of any kind.
- **Demo.** A plain HTML, CSS and JavaScript page. The rules come from chess.js, the model runs through ONNX Runtime Web, and the page shows the model's five best candidate moves with their probabilities.
- **Probe.** One linear layer per board, trained to read the contents of each square from one layer's activations, compared against an untrained model and a majority-class baseline.

Built with Python 3.12, PyTorch, python-chess, NumPy, pytest, ONNX Runtime and uv.

## Targets

These are goals set before training, not results. They will be replaced by measured numbers.

| Measure | Target |
|---|---|
| First choice is a legal move, no rule masking | above 99% |
| Against a random mover | wins nearly every game |
| Against Stockfish at its lowest skill level | wins a majority |
| Reply time in the browser | about one second |
| Probe accuracy | well above an untrained model |

## What it is not

- **Not an engine.** It does no search. It plays the single move it predicts, the way a person plays a blitz move on instinct.
- **Not strong.** The aim is sensible club-beginner chess from a small model trained in one night, and an honest measurement of how far that gets.
- **Not built on a model library.** PyTorch supplies tensors, automatic differentiation and the optimiser. Everything else is in this repository.

## Roadmap

Built one part at a time: a part ships only when it is finished and tested.

| | Step | What it covers |
|:-:|---|---|
| ⏳ | **1 · Data** | Project setup, tokenizer, dump filtering, dataset files, batch loader |
| 🗓️ | **2 · Model and training** | The transformer, the training loop, a first checkpoint on a sample |
| 🗓️ | **3 · Evaluation** | The full training run, legal-move rate, accuracy, matches, charts |
| 🗓️ | **4 · Browser demo** | ONNX export, quantisation, the playable page, deployment |
| 🗓️ | **5 · Probe and results** | Linear probe for board state, this page rewritten with measured results |

## Learn more

The [wiki](https://github.com/GaryCharbel/chess-gpt/wiki) has a page for each part: what it does, why it is built that way, and the concepts behind it.

## Credits

Games come from the [Lichess open database](https://database.lichess.org/), released under Creative Commons CC0. Engine matches use [Stockfish](https://stockfishchess.org/). Chess rules in Python come from [python-chess](https://github.com/niklasf/python-chess) and in the browser from [chess.js](https://github.com/jhlywa/chess.js).

## License

[MIT](LICENSE)
