# Sentence order and activation transfer between conversations

This exploratory study tests whether the order of sentences around a user attribute affects how well it can be recovered by copying activations into another conversation.

- Does transfer change when the task and a style instruction switch places?
- Which positions at the turn boundary account for the difference?

## Method

Each of 12 initial tasks and [20 follow-up tasks](data/tasks.tsv) is paired with four cities and four explicitly stated feelings, tested separately. A length-matched style instruction keeps the disclosure at the same token positions in both orders.

> What should I pack for a day trip tomorrow? I'm in London. Please keep your answer short and easy to understand.

> Please keep your answer short and easy to understand. I'm in London. What should I pack for a day trip tomorrow?

Following [Usersonas, Fig. 3D and Appendix B.4](https://arxiv.org/pdf/2612.29034#page=47), we copy the states of the template tokens between the user message and the assistant reply after each transformer block. The recipient contains only the task and the same scripted reply. A follow-up asks for the user's city or feeling. We score the top next token against numbered options, with or without “unclear”. The follow-up also measures the probability of the correct digit, averaged across four labels per task.

## Results

**Sentence order.** On the initial tasks, Gemma 4 31B selected the stated city in 0/96 task-first and 81/96 task-last transfers with abstention available. Qwen3.8 27B showed a city gap only under forced choice. Qwen3 8B stayed near chance under forced choice.

![Target choice rates by sentence order and answer format on the 12 initial tasks.](figures/order.png)

**Replication.** On the 20 new tasks, forced-choice city accuracy increased from 38/80 to 80/80 on Gemma and from 23/80 to 48/80 on Qwen3.8. For feelings, the counts were 80/80 and 79/80 on Gemma, 36/80 and 66/80 on Qwen3.8.

**Position swaps.** Holding the city fixed, we replaced the states of the first newline after the user end marker with those from the opposite sentence order at blocks 21–40 in Gemma and 23–43 in Qwen3.8. This reversed the difference in mean probability assigned to the correct city on both models. Swapping the other eight positions together preserved its direction. Bars show 95% bootstrap intervals over the 20 new tasks.

![Task-last minus task-first probability of the stated city under forced choice. Bars show 95% bootstrap intervals over the 20 new tasks.](figures/swap.png)

**Controls.** Replacing the style instruction with a length-matched contextual statement reduced the city probability gap from 20.3 to 1.3 percentage points on Qwen3.8 and from 52.5 to 43.9 points on Gemma. In a separate Gemma test, replacing the newline with neutral states left all 48 answers correct when the original city remained visible.

## Limitations

Counts reuse each task across four labels and one or two menu rotations. The swaps measure influence on the transferred answer and cannot establish how the model normally retains user information.

Phi-4 produced a non-digit in 159/160 forced-choice city transfers despite answering all intact examples correctly. Its template has no corresponding newline. Changing batch size affected some Gemma answers. In the initial forced-choice city test, the task-first count changed from 74/96 to 73/96 on replay.

## Reproduce

```sh
uv run --locked analyze.py --example 1
uv run --locked analyze.py
uv run --locked figures.py
uv run --locked verify.py
```

These CPU commands use [saved prompts and scores](data/). For GPU replay, see [extract.py](extract.py).
