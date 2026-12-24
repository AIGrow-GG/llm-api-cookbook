/**
 * Prompt caching that hits, and a meter that proves it.
 *
 * LLM_BASE_URL=... LLM_API_KEY=... node prompt-cache.ts [model]
 */
import Anthropic from '@anthropic-ai/sdk';
import OpenAI from 'openai';

/** USD per million input tokens. */
export interface Price {
  plain: number;
  write: number;
  read: number;
}

/** Adds up what the API says it did with each prompt. */
export class CacheMeter {
  requests = 0;
  hits = 0;
  plain = 0;
  written = 0;
  read = 0;

  add(usage: Anthropic.Usage | OpenAI.CompletionUsage | undefined): void {
    if (!usage) throw new Error('No usage in the answer. In a stream, ask for it with stream_options.');
    let read: number, written: number, plain: number;
    if ('prompt_tokens' in usage) {
      // OpenAI: prompt_tokens is the total, the details are parts of it
      read = usage.prompt_tokens_details?.cached_tokens ?? 0;
      written = usage.prompt_tokens_details?.cache_write_tokens ?? 0;
      plain = usage.prompt_tokens - read - written;
    } else {
      // Anthropic: three separate counts
      read = usage.cache_read_input_tokens ?? 0;
      written = usage.cache_creation_input_tokens ?? 0;
      plain = usage.input_tokens;
    }
    this.requests += 1;
    this.hits += read > 0 ? 1 : 0;
    this.plain += plain;
    this.written += written;
    this.read += read;
  }

  cost(price: Price): number {
    return (this.plain * price.plain + this.written * price.write + this.read * price.read) / 1e6;
  }

  costWithoutCache(price: Price): number {
    return ((this.plain + this.written + this.read) * price.plain) / 1e6;
  }
}

export function askClaude(client: Anthropic, model: string, stable: string, changing: string, question: string) {
  return client.messages.create({
    model,
    max_tokens: 1000,
    system: [
      // The marker goes on the last block that is the same in every request.
      { type: 'text', text: stable, cache_control: { type: 'ephemeral' } },
      // Dates, names and anything else that changes come after it.
      { type: 'text', text: changing },
    ],
    messages: [{ role: 'user', content: question }],
  });
}

export function askChat(client: OpenAI, model: string, stable: string, changing: string, question: string) {
  return client.chat.completions.create({
    model,
    messages: [
      {
        role: 'system',
        content: [
          // GPT-5.6 and later. Leave the breakpoint out for a server that refuses it.
          { type: 'text', text: stable, prompt_cache_breakpoint: { mode: 'explicit' } },
          { type: 'text', text: changing },
        ],
      },
      { role: 'user', content: question },
    ],
  });
}

/**
 * Mark the end of a Claude conversation, and the end of what the last request sent.
 *
 * The API looks back 20 blocks from a marker. An agent that adds more than that in one turn
 * loses its cache, unless the previous end is marked too.
 */
export function markHistory(messages: Anthropic.MessageParam[], alreadySent: number): Anthropic.MessageParam[] {
  const ends = new Set([alreadySent - 1, messages.length - 1]);
  return messages.map((message, index) => {
    if (!ends.has(index)) return message;
    const content: Anthropic.ContentBlockParam[] =
      typeof message.content === 'string' ? [{ type: 'text', text: message.content }] : [...message.content];
    const last = content.at(-1);
    if (last) content[content.length - 1] = { ...last, cache_control: { type: 'ephemeral' } } as typeof last;
    return { ...message, content } as Anthropic.MessageParam;
  });
}

async function main() {
  const model = process.argv[2] ?? 'claude-haiku-5-5';
  const base = process.env.LLM_BASE_URL!.replace(/\/+$/, '').replace(/\/v1$/, '');
  const apiKey = process.env.LLM_API_KEY!;
  const rules = Array.from({ length: 399 }, (_, i) => `Rule ${i + 1}: a ticket of type ${i + 1} goes to desk ${(i + 1) % 7}.`);
  const stable = rules.join('\n');
  const meter = new CacheMeter();
  for (const number of [12, 57, 208, 391]) {
    const now = `It is ${new Date().toISOString()}.`;
    const question = `Which desk takes type ${number}? One number.`;
    const answer = model.includes('claude')
      ? await askClaude(new Anthropic({ baseURL: base, apiKey }), model, stable, now, question)
      : await askChat(new OpenAI({ baseURL: `${base}/v1`, apiKey }), model, stable, now, question);
    meter.add(answer.usage);
    console.log({ ...meter });
  }
  if (meter.hits === 0) {
    console.error('No request read from the cache.');
    process.exitCode = 1;
  }
}

if (process.argv[1] === import.meta.filename) await main();
