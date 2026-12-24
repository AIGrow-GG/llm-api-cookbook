# Stream an answer to a browser

The API key cannot go to the browser, so a server of yours stands in the middle. Four things go wrong there:

- **The text arrives all at once.** A proxy is holding it. `x-accel-buffering: no` is for nginx and `no-transform` stops compression, which waits for more text before it sends any.
- **Line breaks vanish or split an event.** In server-sent events an empty line ends the event. The text travels as JSON, so its own line breaks are safe.
- **The connection drops while the model thinks.** Nothing is written for a minute and a proxy closes the line ([pydantic-ai#12285](https://github.com/pydantic/pydantic-ai/issues/12285)). A comment every 15 seconds keeps it open.
- **The reader leaves and the model keeps writing.** When the tab closes, the server hangs up on the model.

The server answers its own page only. Without that check any site you visit could send prompts through it, on your key. Put your own domain in `HOSTS` when you deploy it.

The page is one HTML file with no library. It uses `fetch`, because `EventSource` cannot send a POST. An answer that was cut says so, also when it was cut by `max_tokens`.

## Run it

```sh
python browser_stream.py claude-haiku-5-5
node browser-stream.ts gpt-6-luna
```

Then open http://127.0.0.1:8000.

## Measured

The tab is closed a third of a second into an answer of about 200 pieces. The server hangs up on the model before piece 40, and also when the model is silent at that moment.

Whether hanging up saves money depends on the provider. Some stop writing. Others finish the answer and bill it, and [AIGROW is one of those](https://aigrow.gg/ai-api/guide#streaming). Ask yours, and keep `max_tokens` low.

## Limits

- The server listens on your machine and asks nobody who they are. Before you publish it, check the user and their budget (recipe [03](../03-budget-guard)).
- In Python a request can be ended only once the provider has begun to reply. A tab closed before that hangs up at the first byte.
- The Python version uses a thread for each reader, which is fine for an example and for a small team.

More: [server-sent events on MDN](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events).
