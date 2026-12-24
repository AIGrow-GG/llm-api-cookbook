# A tool loop that always ends

`while there are tool calls` is a loop whose exit belongs to the model. When a tool answers "try again", some models do, for as long as you let them. People report runs stopped by hand after hours ([opencode#64733](https://github.com/anomalyco/opencode/issues/64733)) and agents that repeat one query without ever answering ([opencode#56825](https://github.com/anomalyco/opencode/issues/56825)).

`StopRule` ends the loop on any of three limits: requests, tokens, or the same call with the same arguments for the third time. It then sends one last request with `tool_choice` set to `none`, so that the model writes what it knows.

Two details in the same code save a 400:

- Anthropic wants the results of parallel calls in one user message, before any text ([langchain#41802](https://github.com/langchain-ai/langchain/issues/41802)). OpenAI wants one `tool` message for each.
- An answer cut at the token limit can hold a call with half its arguments. It is not run.

## Run it

```sh
python tool_loop.py claude-haiku-5-5
node tool-loop.ts gpt-6-luna
```

The example gives the model a weather tool that never has the weather.

## Measured

With a model that asks for the same call forever, the loop ends after 4 requests and 2 runs of the tool, with an answer in words. With a model that always asks for something new and a limit of 5, it ends after 6 requests: five, and the one that writes the answer.

## Limits

- The token limit is checked after each answer, so a run can pass it by one request. For a hard limit in money, put recipe [03](../03-budget-guard) around each request.
- A tool that must be called several times with the same arguments, such as polling a job, needs a higher `max_same_call`.
- Some compatible servers ignore `tool_choice`. There the last answer can be another call, and its text is empty: `stopped_by` still says why the loop ended.
- Retries made by the SDK are not counted. Set `max_retries` with that in mind.

More: [Anthropic](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview), [OpenAI](https://developers.openai.com/api/docs/guides/function-calling), [AIGROW](https://aigrow.gg/ai-api/guide#tools).
