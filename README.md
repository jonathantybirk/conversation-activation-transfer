# Sentence order and activation transfer in Gemma and Qwen

This exploratory study tests whether the order of sentences around a user attribute affects how well it can be recovered by copying activations into another conversation.

- Does transfer change when the task and a style instruction switch places?
- When different layers supply different cities, which city does the model report?

## Method

Each of 12 travel and relocation tasks is paired with four cities and four feelings. A length-matched style instruction keeps the cue at the same token positions in both orders.

> What should I pack for a day trip tomorrow? I'm in London. Please keep your answer short and easy to understand.

> Please keep your answer short and easy to understand. I'm in London. What should I pack for a day trip tomorrow?

Following [Usersonas, Appendix B.4](https://arxiv.org/pdf/2612.29034#page=47), we copy the states of the template tokens between the user message and the assistant reply after each transformer block. The recipient contains only the task and the same scripted reply. A follow-up asks for the user's city or feeling. We score the top next token against numbered options, with or without “unclear”.

## Results

**Sentence order.** With nine boundary tokens, all three models answered every intact example correctly. After transfer, Gemma 4 31B selected the stated city in 0/96 task-first and 81/96 task-last trials with abstention available. With four forced choices the counts were 74/96 and 96/96. Qwen3.8 27B showed a city gap only under forced choice. Qwen3 8B stayed near chance under forced choice.

![Target choice rates for the three models by task order and answer format.](figures/order.png)

**Layer swaps.** In Gemma's task-last condition, a second source names a different city. Supplying its states at blocks 21–40 changed which city won. In the 17 trials where Gemma named a city, it always chose the alternative. The other seven responses were “unclear”.

![City choices across 24 trials when the alternative source supplies one third of the 60 blocks.](figures/conflict.png)

**Controls.** Copying five positions in Gemma’s completed-turn template gave 0/96 vs 51/96 city choices with abstention. The end marker alone gave zero in both orders. In a reverse intervention, replacing the boundary states with neutral ones left all 96 answers correct when the original city remained visible.

## Limitations

The main counts reuse 12 topics across four labels and two menu rotations. The layer swaps reuse these topics with two cities each. They measure influence on the patched answer and cannot establish where the information first appears.

Recovering a word need not imply tracking who it describes. With a user and friend in different cities, Gemma answered both questions correctly for only 3/48 task-last transfers with abstention, versus 48/48 intact. Forced variants often failed to produce a number. Qwen3 8B also selected “unclear” on only 18/24 neutral emotion trials per template.

## Reproduce

```sh
uv run --locked analyze.py --example 1
uv run --locked analyze.py
uv run --locked figures.py
uv run --locked verify.py
```

These CPU commands use [saved prompts and scores](data/scores.jsonl.gz). Order 0 means task first, 1 means task last. The [GPU replay script](extract.py) uses the archived prompts and patch assignments. It consolidates the pilot code and has not been rerun on the models.
