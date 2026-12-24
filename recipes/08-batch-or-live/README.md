# Batch or live: compare the cost first

Both makers charge half in a batch, which makes a batch look like the cheap choice for anything that can wait. It is, unless the requests share a long prompt. On Claude Opus 5.6 a live request reads that prompt from the cache at a twentieth of the input rate. In a batch the requests run together and in any order, so a hit is luck.

`compare` gives the four prices for a job. The two batch prices are the ends of a range.

The second half of the recipe runs the batch and sorts what comes back. Results arrive in any order and some are not answers, so each one lands in one of three places: `done`, `send_again` (expired, canceled, failed on their side) or `fix_first` (refused by the provider or the model, or cut at the token limit: sending the same request again changes nothing). OpenAI writes answers and errors to two different files, and code that reads only the first loses requests without noticing. When it refuses the whole file, the recipe raises its reasons as an error.

## Run it

```sh
python batch_or_live.py claude-haiku-5-5
node batch-or-live.ts gpt-6-luna
```

The provider needs a batch endpoint. Many compatible gateways have none, and answer 404.

## Measured

1,000 requests with 10,000 shared tokens, 200 of their own and 300 of answer, at the list price of Claude Opus 5.6 on 24 December 2026:

| | Cost |
| --- | --- |
| Live | $46.80 |
| Batch, no cache hit | $23.40 |
| **Live, with a cache** | **$8.85** |
| Batch, every request hits | $4.42 |

Without a shared prompt the batch is always half.

## Limits

- `compare` assumes the live requests keep the cache alive: no pause longer than the life of an entry (five minutes on Claude), and one request alone at the start (recipe [06](../06-long-documents)).
- A batch can take up to 24 hours. Requests that are still waiting then come back as expired, and Anthropic does not bill them.
- The loop waits inside one process. In production, store the batch id and look again from a scheduled job.

More: [Anthropic](https://platform.claude.com/docs/en/build-with-claude/batch-processing), [OpenAI](https://developers.openai.com/api/docs/guides/batch).
