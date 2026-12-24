# A budget per user that holds under load

The usual guard reads what a user has spent, compares it with the cap, sends the request and adds the cost at the end. Twenty requests that arrive together all read the same total, and all twenty pass. The cost of an answer is known only when it is finished, so the gap lasts as long as the model writes.

Here one SQL statement checks and holds the worst case before the request leaves: the prompt plus the whole of `max_tokens`. When the answer arrives, the hold is replaced by the real cost. A request that was refused, with a 4xx or a 529, gives its money back. One that was lost on the way or ended in a 500 or a 504 keeps the worst case, because the provider may have billed it. The SDK's own retries are off here: one hold pays for one request.

The settling matters as much as the hold. In [litellm#43732](https://github.com/BerriAI/litellm/issues/43732) a key over its budget is let in again before its spending is written down, and in [litellm#45895](https://github.com/BerriAI/litellm/issues/45895) a hold is never released.

## Run it

```sh
python budget_guard.py claude-haiku-5-5
node budget-guard.ts gpt-6-luna
```

Put your model's prices in `main` first. It asks five questions on a small budget and prints what was spent after each.

## Measured

Twenty requests at the same moment, from a user with money for five:

| | Answered | Spent |
| --- | --- | --- |
| Read, compare, call, add | 20 | 4 times the cap |
| Hold the worst case first | 5 | within the cap |

The example uses SQLite so that it runs anywhere. The same `UPDATE` on PostgreSQL 17, from twenty connections at once, also let exactly five through (`postgres.sh`).

## Limits

- The hold counts one token for each byte of the prompt, which is never too low and about four times too high for English. With long prompts and small budgets that refuses requests that would have fitted: count them with recipe [09](../09-count-tokens) instead.
- Images and files are not in the count. Add their tokens to the hold before you send any.
- The price has one input rate. With a cache in play, price the three kinds of input tokens as recipe [01](../01-prompt-cache) does.
- If the process dies in the middle of a request, its hold stays. Store each hold with a time and release the old ones.

More: a provider can also cap a key on its side, which protects you when your own code is wrong: [Anthropic](https://platform.claude.com/docs/en/api/rate-limits), [OpenAI](https://developers.openai.com/api/docs/guides/rate-limits), [AIGROW](https://aigrow.gg/ai-api/guide#keys).
