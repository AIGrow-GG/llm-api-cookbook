# Structured output that survives a cut answer

A schema guarantees the shape of a finished answer. When the answer hits `max_tokens` it stops in the middle of an object, and the JSON does not parse. Raising the limit moves the problem to a longer list, and starting over pays twice for the same items.

With a list you can keep every item that is whole and ask only for the ones after the last. `complete_items` finds them by reading one object at a time, so a bracket inside a string does no harm.

The stop reason has to be checked first. `max_tokens` and `length` mean cut. A refusal is a different case and must not become an empty list. Not every gateway passes the reason on correctly ([litellm#58766](https://github.com/BerriAI/litellm/issues/58766), [pydantic-ai#17779](https://github.com/pydantic/pydantic-ai/issues/17779)).

## Run it

```sh
python structured_output.py claude-haiku-5-5
node structured-output.ts gpt-6-luna
```

It asks for the 118 chemical elements with a limit too low for all of them.

## Measured

A list of 40 items that weighs 329 tokens, with 200 allowed:

- The first answer holds 24 whole items. The second request brings the other 16, and all 40 come out once and in order.
- `messages.parse()` of `anthropic` 2.25.0 raises a pydantic `ValidationError` on the same answer. Its message never mentions the limit.
- `chat.completions.parse()` of both `openai` SDKs raises `LengthFinishReasonError`, which at least says why.

## Limits

- It works for a list of objects under one key. For a single deep object, raise the limit or split the schema.
- Items need an order the model can follow: numbers, dates, the order of the source text.
- Hidden reasoning counts towards the limit. If not one item fits, the recipe stops and says so.
- Some compatible servers ignore the schema and answer in prose. That raises an error and never becomes an empty list.

More: [Anthropic](https://platform.claude.com/docs/en/build-with-claude/structured-outputs), [OpenAI](https://developers.openai.com/api/docs/guides/structured-outputs), [AIGROW](https://aigrow.gg/ai-api/guide#structured).
