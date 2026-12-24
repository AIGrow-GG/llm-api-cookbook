/**
 * Move to a second provider in the middle of a stream, and keep what the reader already has.
 *
 * LLM_BASE_URL=... LLM_API_KEY=... LLM_FALLBACK_BASE_URL=... LLM_FALLBACK_API_KEY=... \
 *     node stream-fallback.ts [model] [fallback model]
 */
import Anthropic from '@anthropic-ai/sdk';
import OpenAI from 'openai';

const CONTINUE =
  'Your answer was cut off. Continue from the exact character where it stops. ' +
  'Do not repeat any of it and do not comment on the interruption.';

export interface Message {
  role: 'user' | 'assistant';
  content: string;
}
export type Stream = (messages: Message[]) => AsyncIterable<string>;
export type Event =
  | { type: 'text'; value: string }
  /** `kept` is how many characters were already delivered. */
  | { type: 'switched'; provider: string; reason: string; kept: number };

/** The connection closed politely, but the answer never said it was finished. */
export class StreamCut extends Error {}

export function claude(client: Anthropic, model: string, maxTokens = 4000): Stream {
  return async function* (messages) {
    let finished = false;
    const events = await client.messages.create({ model, max_tokens: maxTokens, messages, stream: true });
    for await (const event of events) {
      if (event.type === 'content_block_delta' && event.delta.type === 'text_delta') yield event.delta.text;
      finished ||= event.type === 'message_stop';
    }
    if (!finished) throw new StreamCut('no message_stop');
  };
}

export function chat(client: OpenAI, model: string): Stream {
  return async function* (messages) {
    let finished = false;
    const chunks = await client.chat.completions.create({ model, messages, stream: true });
    for await (const chunk of chunks) {
      for (const choice of chunk.choices) {
        // the usage chunk has none
        if (choice.delta.content) yield choice.delta.content;
        finished ||= choice.finish_reason !== null;
      }
    }
    if (!finished) throw new StreamCut('no finish_reason');
  };
}

export async function* streamWithFallback(
  providers: { name: string; stream: Stream }[],
  messages: Message[],
): AsyncGenerator<Event> {
  let sent = '';
  for (const [position, { stream }] of providers.entries()) {
    try {
      const resumed: Message[] = [
        { role: 'assistant', content: sent },
        { role: 'user', content: CONTINUE },
      ];
      const source = sent ? withoutOverlap(sent, stream([...messages, ...resumed])) : stream(messages);
      for await (const value of source) {
        sent += value;
        yield { type: 'text', value };
      }
      return;
    } catch (error) {
      const next = providers[position + 1];
      // A 400 moves on too: a spent limit arrives as one, and so does a prompt too long for this model.
      if (!next) throw error;
      yield { type: 'switched', provider: next.name, reason: String(error), kept: sent.length };
    }
  }
}

/** Models often repeat the last few words before going on. Drop them. */
async function* withoutOverlap(sent: string, source: AsyncIterable<string>, window = 80) {
  let head = '';
  let collecting = true;
  for await (const piece of source) {
    if (!collecting) {
      yield piece;
      continue;
    }
    head += piece;
    if (head.length < window) continue;
    collecting = false;
    yield trim(sent, head);
  }
  if (collecting && head) yield trim(sent, head);
}

export function trim(sent: string, head: string, shortest = 8): string {
  for (let size = Math.min(sent.length, head.length); size >= shortest; size--) {
    if (sent.endsWith(head.slice(0, size))) return head.slice(size);
  }
  return head;
}

async function main() {
  const provider = (prefix: string, model: string) => {
    const base = process.env[`${prefix}_BASE_URL`]!.replace(/\/+$/, '').replace(/\/v1$/, '');
    const settings = { apiKey: process.env[`${prefix}_API_KEY`]!, maxRetries: 0, timeout: 30_000 };
    const stream = model.includes('claude')
      ? claude(new Anthropic({ ...settings, baseURL: base }), model)
      : chat(new OpenAI({ ...settings, baseURL: `${base}/v1` }), model);
    return { name: model, stream };
  };
  const [first = 'claude-haiku-5-5', second = 'gpt-6-luna'] = process.argv.slice(2);
  const providers = [provider('LLM', first), provider('LLM_FALLBACK', second)];
  const question: Message[] = [{ role: 'user', content: 'Explain how TCP slow start works, in 150 words.' }];
  for await (const event of streamWithFallback(providers, question)) {
    process.stdout.write(event.type === 'text' ? event.value : `\n${JSON.stringify(event)}\n`);
  }
  console.log();
}

if (process.argv[1] === import.meta.filename) await main();
