/**
 * A long list in JSON that survives an answer cut at max_tokens.
 *
 * LLM_BASE_URL=... LLM_API_KEY=... node structured-output.ts [model]
 */
import Anthropic from '@anthropic-ai/sdk';
import OpenAI from 'openai';

export interface Answer {
  text: string;
  stop: 'done' | 'cut' | 'refused';
}
export type Ask = (prompt: string) => Promise<Answer>;
type Schema = Record<string, unknown>;

export function claude(client: Anthropic, model: string, schema: Schema, maxTokens: number): Ask {
  const stops: Record<string, Answer['stop']> = {
    max_tokens: 'cut',
    model_context_window_exceeded: 'cut',
    end_turn: 'done',
  };
  return async (prompt) => {
    const message = await client.messages.create({
      model,
      max_tokens: maxTokens,
      messages: [{ role: 'user', content: prompt }],
      output_config: { format: { type: 'json_schema', schema } },
    });
    const text = message.content.map((block) => (block.type === 'text' ? block.text : '')).join('');
    return { text, stop: stops[message.stop_reason ?? ''] ?? 'refused' };
  };
}

export function chat(client: OpenAI, model: string, schema: Schema, maxTokens: number): Ask {
  const stops: Record<string, Answer['stop']> = { length: 'cut', stop: 'done' };
  return async (prompt) => {
    const completion = await client.chat.completions.create({
      model,
      max_completion_tokens: maxTokens,
      messages: [{ role: 'user', content: prompt }],
      response_format: { type: 'json_schema', json_schema: { name: 'answer', strict: true, schema } },
    });
    const choice = completion.choices[0]!;
    const stop = choice.message.refusal ? 'refused' : (stops[choice.finish_reason] ?? 'refused');
    return { text: choice.message.refusal || (choice.message.content ?? ''), stop };
  };
}

/** Every whole object of the array `key`, from JSON that may stop anywhere. */
export function completeItems<T>(text: string, key: string): T[] {
  const items: T[] = [];
  const opening = new RegExp(`"${key.replace(/\W/g, '\\$&')}"\\s*:\\s*\\[`).exec(text);
  let at = opening ? opening.index + opening[0].length : text.length;
  for (;;) {
    while (/[\s,]/.test(text[at] ?? '')) at++;
    const end = text[at] === '{' ? endOfObject(text, at) : -1;
    if (end < 0) break; // the array is over, or this is the item that was cut
    items.push(JSON.parse(text.slice(at, end)) as T);
    at = end;
  }
  return items;
}

/** The position after the brace that closes the one at `start`, or -1 when it never closes. */
function endOfObject(text: string, start: number): number {
  let depth = 0;
  let quoted = false;
  for (let i = start; i < text.length; i++) {
    const char = text[i];
    if (quoted) {
      if (char === '\\') i++;
      else if (char === '"') quoted = false;
    } else if (char === '"') quoted = true;
    else if (char === '{') depth++;
    else if (char === '}' && --depth === 0) return i + 1;
  }
  return -1;
}

/** Ask, keep the whole items, and ask again only for the ones after the last. */
export async function extractAll<T>(ask: Ask, prompt: string, key: string, rounds = 10): Promise<T[]> {
  const items: T[] = [];
  for (let round = 0; round < rounds; round++) {
    const soFar = `\n\nThe list already ends with ${JSON.stringify(items.at(-1))}. Give only what follows it.`;
    const answer = await ask(prompt + (items.length ? soFar : ''));
    if (answer.stop === 'refused') {
      throw new Error(`No usable answer after ${items.length} items: ${answer.text.slice(0, 200)}`);
    }
    if (answer.stop === 'done') {
      const rest = JSON.parse(answer.text)[key]; // throws when the server ignored the schema
      if (!Array.isArray(rest)) throw new Error(`No list called ${key} in the answer`);
      return [...items, ...rest];
    }
    const found = completeItems<T>(answer.text, key);
    items.push(...found);
    if (!found.length) {
      throw new Error('Not one item fits. Raise max_tokens: hidden reasoning counts towards it too.');
    }
  }
  throw new Error(`Still cut after ${rounds} rounds and ${items.length} items`);
}

export const ELEMENTS: Schema = {
  type: 'object',
  properties: {
    elements: {
      type: 'array',
      items: {
        type: 'object',
        properties: { number: { type: 'integer' }, symbol: { type: 'string' } },
        required: ['number', 'symbol'],
        additionalProperties: false,
      },
    },
  },
  required: ['elements'],
  additionalProperties: false,
};

async function main() {
  const model = process.argv[2] ?? 'claude-haiku-5-5';
  const base = process.env.LLM_BASE_URL!.replace(/\/+$/, '').replace(/\/v1$/, '');
  const apiKey = process.env.LLM_API_KEY!;
  const ask = model.includes('claude')
    ? claude(new Anthropic({ baseURL: base, apiKey }), model, ELEMENTS, 900)
    : chat(new OpenAI({ baseURL: `${base}/v1`, apiKey }), model, ELEMENTS, 900);
  const items = await extractAll(ask, 'List chemical elements 1 to 118 in order.', 'elements');
  console.log(`${items.length} items, from`, items[0], 'to', items.at(-1));
}

if (process.argv[1] === import.meta.filename) await main();
