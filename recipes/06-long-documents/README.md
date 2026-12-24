# Many questions on a long document, paid in full once

What each approach does to the bill:

- **Uploading the file.** A file id makes the request smaller. The tokens of the file are still billed on every question.
- **Sending all the questions at once.** A cache entry can be read only after the first answer has started. Questions sent together find nothing and each one pays to write the same entry.
- **One question first, then the rest.** The first one writes the document to the cache, the others read it. This is the recipe.

The document goes before the question, with the marker on the document. Put the question first and nothing is shared.

## Run it

```sh
python long_documents.py report.txt claude-haiku-5-5
node long-documents.ts report.txt gpt-6-luna
```

It asks four questions and prints, for each, the tokens at full price and the tokens read from the cache. An answer that stopped at a limit is marked as cut.

## Measured

Eight questions on a document of 20,000 tokens, on the stub, input only, at the list price of Claude Opus 5.6 on 24 December 2026:

| | Cost |
| --- | --- |
| All at once, with a cache marker | $0.80 |
| No cache | $0.64 |
| One first, then seven together | $0.13 |

The first question is slower to wait for, since the others leave only when it has been answered.

## Limits

- In the OpenAI format the marker is `prompt_cache_breakpoint`, which OpenAI takes [from GPT-5.6 on](https://developers.openai.com/api/docs/guides/prompt-caching). When a model or a gateway refuses it, the recipe sends the question again without it and relies on the automatic cache. For earlier models that is enough. GPT-5.6 and later save the prompt only at the end of the last message, so without the marker they pay for the document every time: look at the tokens the recipe prints.
- The document must fit in the model's window with the question and the answer. Recipe [09](../09-count-tokens) tells you before you send it.
- On Claude the entry lives five minutes from its last use. For questions that come one by one over a day, compare the price of the one hour cache with paying again.
- The code takes plain text. A PDF goes in the same block as base64, and its pages are billed as text and as images.

More: [Anthropic on PDFs](https://platform.claude.com/docs/en/build-with-claude/pdf-support), [OpenAI on caching](https://developers.openai.com/api/docs/guides/prompt-caching), [AIGROW](https://aigrow.gg/ai-api/guide#cache).
