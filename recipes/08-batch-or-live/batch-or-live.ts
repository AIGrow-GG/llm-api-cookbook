/**
 * What a job costs live, live with a cache, and in a batch. Then run the batch and sort its results.
 *
 * LLM_BASE_URL=... LLM_API_KEY=... node batch-or-live.ts [model]
 */
import { setTimeout as pause } from 'node:timers/promises';
import Anthropic from '@anthropic-ai/sdk';
import OpenAI, { toFile } from 'openai';

/** USD per million tokens, live. */
export interface Price {
  input: number;
  cacheWrite: number;
  cacheRead: number;
  output: number;
  /** Both makers charge half in a batch. */
  batch?: number;
}

export interface Job {
  requests: number;
  /** Tokens at the start of every prompt, the same in all of them. */
  shared: number;
  /** Tokens of the prompt that belong to one request. */
  own: number;
  /** Tokens of one answer. */
  output: number;
}

/** USD for the whole job. The two batch lines are the ends of a range: cache hits in a batch are luck. */
export function compare(job: Job, price: Price) {
  const batch = price.batch ?? 0.5;
  const rest = job.requests * (job.own * price.input + job.output * price.output);
  const sharedEachTime = job.requests * job.shared * price.input;
  const sharedCached = job.shared * (price.cacheWrite + (job.requests - 1) * price.cacheRead);
  return {
    live: (rest + sharedEachTime) / 1e6,
    'live, cached': (rest + sharedCached) / 1e6,
    'batch, no hit': ((rest + sharedEachTime) * batch) / 1e6,
    'batch, every hit': ((rest + sharedCached) * batch) / 1e6,
  };
}

/** Results come back in any order and not all of them are answers. */
export interface Sorted {
  done: Record<string, string>;
  /** Expired, canceled or failed on their side. */
  sendAgain: string[];
  /** Refused: the same request fails again. */
  fixFirst: Record<string, string>;
}

export async function batchClaude(
  client: Anthropic,
  model: string,
  prompts: Record<string, string>,
  { every = 30, maxTokens = 4000 } = {},
): Promise<Sorted> {
  let batch = await client.messages.batches.create({
    requests: Object.entries(prompts).map(([custom_id, content]) => ({
      custom_id,
      params: { model, max_tokens: maxTokens, messages: [{ role: 'user', content }] },
    })),
  });
  while (batch.processing_status !== 'ended') {
    await pause(every * 1000);
    batch = await client.messages.batches.retrieve(batch.id);
  }
  const out: Sorted = { done: {}, sendAgain: [], fixFirst: {} };
  for await (const { custom_id, result } of await client.messages.batches.results(batch.id)) {
    if (result.type === 'succeeded' && !['end_turn', 'stop_sequence'].includes(result.message.stop_reason!)) {
      out.fixFirst[custom_id] = `ended with ${result.message.stop_reason}`;
    } else if (result.type === 'succeeded') {
      const texts = result.message.content.map((block) => (block.type === 'text' ? block.text : ''));
      out.done[custom_id] = texts.join('');
    } else if (result.type === 'errored' && result.error.error.type === 'invalid_request_error') {
      out.fixFirst[custom_id] = result.error.error.message;
    } else out.sendAgain.push(custom_id);
  }
  return out;
}

export async function batchChat(
  client: OpenAI,
  model: string,
  prompts: Record<string, string>,
  { every = 30 } = {},
): Promise<Sorted> {
  const lines = Object.entries(prompts).map(([custom_id, content]) =>
    JSON.stringify({
      custom_id,
      method: 'POST',
      url: '/v1/chat/completions',
      body: { model, messages: [{ role: 'user', content }] },
    }),
  );
  const file = await client.files.create({
    file: await toFile(Buffer.from(lines.join('\n')), 'batch.jsonl'),
    purpose: 'batch',
  });
  let batch = await client.batches.create({
    input_file_id: file.id,
    endpoint: '/v1/chat/completions',
    completion_window: '24h',
  });
  while (!['completed', 'failed', 'expired', 'cancelled'].includes(batch.status)) {
    await pause(every * 1000);
    batch = await client.batches.retrieve(batch.id);
  }
  if (batch.status === 'failed') {
    // The file was refused, so not one request ran.
    throw new Error(batch.errors?.data?.map((error) => error.message).join('; '));
  }
  const out: Sorted = { done: {}, sendAgain: [], fixFirst: {} };
  const waiting = new Set(Object.keys(prompts));
  for (const fileId of [batch.output_file_id, batch.error_file_id]) {
    if (!fileId) continue; // two files, read both
    const rows = (await (await client.files.content(fileId)).text()).split('\n').filter(Boolean);
    for (const { custom_id, response } of rows.map((row) => JSON.parse(row))) {
      const status: number = response?.status_code ?? 0;
      if (status === 200 && response.body.choices[0].finish_reason !== 'stop') {
        out.fixFirst[custom_id] = `ended with ${response.body.choices[0].finish_reason}`;
      } else if (status === 200) out.done[custom_id] = response.body.choices[0].message.content;
      else if (status >= 400 && status < 500 && status !== 429) {
        out.fixFirst[custom_id] = response.body.error?.message ?? '';
      } else continue; // stays in the waiting list
      waiting.delete(custom_id);
    }
  }
  out.sendAgain = [...waiting];
  return out;
}

async function main() {
  const model = process.argv[2] ?? 'claude-haiku-5-5';
  const base = process.env.LLM_BASE_URL!.replace(/\/+$/, '').replace(/\/v1$/, '');
  const apiKey = process.env.LLM_API_KEY!;
  const opus56: Price = { input: 4, cacheWrite: 5, cacheRead: 0.2, output: 20 };
  console.log(compare({ requests: 1000, shared: 10_000, own: 200, output: 300 }, opus56));
  const prompts = Object.fromEntries(
    [1, 2, 3].map((n) => [`river-${n}`, `Name river number ${n} of Europe by length.`]),
  );
  console.log(
    model.includes('claude')
      ? await batchClaude(new Anthropic({ baseURL: base, apiKey }), model, prompts)
      : await batchChat(new OpenAI({ baseURL: `${base}/v1`, apiKey }), model, prompts),
  );
}

if (process.argv[1] === import.meta.filename) await main();
