# Check that the model answering is the one you asked for

Between you and a model there may be a router, a reseller or a config file with a default in it. When one of them sends your request to a smaller model, the answer still looks like an answer.

This recipe sends four questions and looks at four signs:

| Sign | What it shows | What it is worth |
| --- | --- | --- |
| The name in the answer | an honest mistake, such as a fallback or an alias | nothing against someone who rewrites the name |
| The prompt tokens, against a reference | the same number added to all: someone puts text before yours | strong: it is on your bill |
| The prompt tokens, against a reference | a different number on each: another tokenizer | strong: another family of models |
| Right answers, against a reference | a clearly weaker model | weak alone: one bad run proves nothing |

The reference is the same model bought from its maker, or from anyone you trust. Without one, only the name is checked.

## Run it

```sh
export LLM_REFERENCE_BASE_URL=https://api.anthropic.com LLM_REFERENCE_API_KEY=...
python model_check.py claude-opus-5-6
node model-check.ts claude-opus-5-6
```

It exits with 1 when something does not add up. A second argument gives the id of the model at the reference, for when the two names differ.

## Measured

On the stub, each case is found by the sign meant for it: a changed name, 812 tokens added to every prompt, another tokenizer, and a weak model behind the right name. That last one passes the first three checks and shows only in the answers.

## Limits

- An empty list means nothing was found. It does not prove that the model is the right one.
- Two models of one family can share a tokenizer, so a smaller sibling is hard to see. More questions, closer to your own work, help more than anything else.
- The questions here are public. Write your own.

[model-check](https://github.com/AIGrow-GG/model-check) is the longer version, with more questions and a report. We resell models, so checking us is fair: [the ids we serve](https://aigrow.gg/ai-api/guide#models).
