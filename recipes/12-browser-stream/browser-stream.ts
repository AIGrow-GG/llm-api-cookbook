/**
 * Stream an answer to a browser: key on the server, no buffering, and a closed tab hangs up on the model.
 *
 * LLM_BASE_URL=... LLM_API_KEY=... node browser-stream.ts [model]     then open http://127.0.0.1:8000
 */
import { readFile } from 'node:fs/promises';
import { createServer, type ServerResponse } from 'node:http';
import { text } from 'node:stream/consumers';
import Anthropic from '@anthropic-ai/sdk';
import OpenAI from 'openai';

const HEADERS = {
  'content-type': 'text/event-stream; charset=utf-8',
  'cache-control': 'no-cache, no-transform', // no-transform stops a proxy from compressing, so buffering
  'x-accel-buffering': 'no', // nginx holds the whole answer back without it
};

// The names this server answers to. A page elsewhere can point a name of its own at your machine.
const HOSTS = ['127.0.0.1', 'localhost'];
// The only endings of a whole answer. "max_tokens" is not one of them, and neither is silence.
const WHOLE = ['end_turn', 'stop_sequence', 'stop'];

/** The answer has no proper end. The message can be shown to the reader. */
class Unfinished extends Error {}

function checkEnd(stop: string | null | undefined): void {
  if (!stop || !WHOLE.includes(stop)) {
    throw new Unfinished(`The answer stopped early (${stop ?? 'connection closed'}).`);
  }
}

/** Opens an answer. Aborting the signal hangs up on the model. */
export type OpenAnswer = (prompt: string, signal: AbortSignal) => AsyncIterable<string>;

export function claudeText(client: Anthropic, model: string): OpenAnswer {
  return async function* (prompt, signal) {
    const events = await client.messages.create(
      { model, max_tokens: 4000, messages: [{ role: 'user', content: prompt }], stream: true },
      { signal },
    );
    let stop: string | null = null;
    let ended = false;
    for await (const event of events) {
      if (event.type === 'content_block_delta' && event.delta.type === 'text_delta') yield event.delta.text;
      if (event.type === 'message_delta') stop = event.delta.stop_reason;
      ended ||= event.type === 'message_stop';
    }
    checkEnd(ended ? stop : null);
  };
}

export function chatText(client: OpenAI, model: string): OpenAnswer {
  return async function* (prompt, signal) {
    const chunks = await client.chat.completions.create(
      { model, messages: [{ role: 'user', content: prompt }], stream: true },
      { signal },
    );
    let stop: string | undefined;
    for await (const chunk of chunks) {
      for (const choice of chunk.choices) {
        if (choice.delta.content) yield choice.delta.content;
        stop = choice.finish_reason ?? stop;
      }
    }
    checkEnd(stop);
  };
}

/**
 * Copy an answer to a browser.
 *
 * A model can think for a minute without a word. A comment every `quiet` seconds keeps proxies
 * from closing the connection during that minute.
 */
export async function relay(open: OpenAnswer, prompt: string, response: ServerResponse, quiet = 15): Promise<void> {
  const upstream = new AbortController();
  response.on('close', () => upstream.abort()); // the tab was closed: stop the model too
  response.on('error', () => upstream.abort());
  response.writeHead(200, HEADERS);
  // JSON keeps a line break in the text from ending the event early.
  const send = (event: string, data: unknown) => response.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
  const heartbeat = setInterval(() => response.write(': still here\n\n'), quiet * 1000);
  try {
    for await (const piece of open(prompt, upstream.signal)) {
      send('text', piece);
      heartbeat.refresh();
    }
    if (!upstream.signal.aborted) send('done', null);
  } catch (error) {
    if (error instanceof Unfinished) send('failed', error.message);
    else if (!upstream.signal.aborted) {
      console.error('upstream:', String(error)); // the details stay here
      send('failed', 'The answer stopped early. Try again.');
    }
  } finally {
    clearInterval(heartbeat);
    response.end();
  }
}

export async function makeServer(open: OpenAnswer, quiet = 15) {
  const page = await readFile(new URL('page.html', import.meta.url));
  return createServer(async (request, response) => {
    if (request.method !== 'POST') {
      response.writeHead(200, { 'content-type': 'text/html; charset=utf-8' }).end(page);
      return;
    }
    // Another site cannot send JSON here without asking first, and nobody answers that question.
    const ownPage = request.headers['content-type'] === 'application/json';
    if (!ownPage || !HOSTS.includes((request.headers.host ?? '').split(':')[0]!)) {
      response.writeHead(403).end();
      return;
    }
    // In a real application: check who is asking, and their budget (recipe 03), before this line.
    let prompt: unknown;
    try {
      prompt = JSON.parse(await text(request)).prompt;
    } catch {
      // not JSON, or the browser left during the upload
    }
    if (typeof prompt === 'string') await relay(open, prompt, response, quiet);
    else response.writeHead(400).end();
  });
}

async function main() {
  const model = process.argv[2] ?? 'claude-haiku-5-5';
  const base = process.env.LLM_BASE_URL!.replace(/\/+$/, '').replace(/\/v1$/, '');
  const apiKey = process.env.LLM_API_KEY!;
  const open = model.includes('claude')
    ? claudeText(new Anthropic({ baseURL: base, apiKey }), model)
    : chatText(new OpenAI({ baseURL: `${base}/v1`, apiKey }), model);
  (await makeServer(open)).listen(8000, '127.0.0.1', () => console.log('http://127.0.0.1:8000'));
}

if (process.argv[1] === import.meta.filename) await main();
