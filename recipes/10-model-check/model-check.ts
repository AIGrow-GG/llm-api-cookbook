/**
 * Is the model that answers the one you asked for? Four signs, and what each one is worth.
 *
 * LLM_BASE_URL=... LLM_API_KEY=... [LLM_REFERENCE_BASE_URL=... LLM_REFERENCE_API_KEY=...] \
 *     node model-check.ts [model] [the same model's id at the reference]
 */
import Anthropic from '@anthropic-ai/sdk';
import OpenAI from 'openai';

// Each has one right answer, and small models miss some of them. Write your own: a public list gets learned.
export const QUESTIONS: Record<string, string> = {
  "How many letters r are in 'strawberry refrigerator carrier'? Reply with the number only.": '10',
  'What is 48271 * 7919? Reply with the number only.': '382258049',
  'What day of the week was 14 March 1879? Reply with the day only.': 'friday',
  'What is the determinant of [[2,7,1],[8,2,8],[1,8,2]]? Reply with the number only.': '-114',
};

export interface Reply {
  model: string;
  text: string;
  promptTokens: number;
}
export type Ask = (prompt: string) => Promise<Reply>;

export interface Profile {
  names: string[];
  promptTokens: number[];
  right: number;
}

export function claude(client: Anthropic, model: string): Ask {
  return async (prompt) => {
    const { usage, content, model: name } = await client.messages.create({
      model,
      max_tokens: 8000,
      messages: [{ role: 'user', content: prompt }],
    });
    return {
      model: name,
      text: content.map((block) => (block.type === 'text' ? block.text : '')).join(''),
      promptTokens:
        usage.input_tokens + (usage.cache_creation_input_tokens ?? 0) + (usage.cache_read_input_tokens ?? 0),
    };
  };
}

export function chat(client: OpenAI, model: string): Ask {
  return async (prompt) => {
    const completion = await client.chat.completions.create({
      model,
      messages: [{ role: 'user', content: prompt }],
    });
    return {
      model: completion.model,
      text: completion.choices[0]?.message.content ?? '',
      promptTokens: completion.usage?.prompt_tokens ?? 0,
    };
  };
}

export async function profile(ask: Ask): Promise<Profile> {
  const out: Profile = { names: [], promptTokens: [], right: 0 };
  for (const [question, answer] of Object.entries(QUESTIONS)) {
    const reply = await ask(question);
    if (!out.names.includes(reply.model)) out.names.push(reply.model);
    out.promptTokens.push(reply.promptTokens);
    if (reply.text.toLowerCase().replaceAll(',', '').includes(answer)) out.right += 1;
  }
  return out;
}

/** claude-opus-5.6, claude-opus-5-6 and vendor/claude-opus-5-6-20261020 are one model. */
export function sameName(asked: string, answered: string): boolean {
  const plain = (name: string) =>
    name.toLowerCase().split('/').at(-1)!.replaceAll('.', '-').replace(/-(\d{8}|\d{4}-\d{2}-\d{2})$/, '');
  return plain(asked) === plain(answered);
}

/** What does not add up. An empty list means nothing was found, not that all is well. */
export function compare(asked: string, tested: Profile, reference?: Profile): string[] {
  const found = tested.names
    .filter((name) => !sameName(asked, name))
    .map((name) => `asked for ${asked}, answered by ${name}`);
  if (!reference) return found;
  const extra = tested.promptTokens.map((tokens, index) => tokens - reference.promptTokens[index]!);
  const first = extra[0]!;
  if (new Set(extra).size > 1) {
    found.push(`the same prompts weigh differently [${extra.join(', ')}]: another tokenizer, so another model`);
  } else if (first !== 0) {
    found.push(`${first > 0 ? '+' : ''}${first} tokens on every prompt: text added or removed before the model`);
  }
  if (tested.right < reference.right - 1) {
    found.push(`${tested.right} right answers against ${reference.right}: run it again, then ask the seller`);
  }
  return found;
}

async function main() {
  const model = process.argv[2] ?? 'claude-haiku-5-5';
  const connect = (prefix: string, name: string) => {
    const base = process.env[`${prefix}_BASE_URL`]!.replace(/\/+$/, '').replace(/\/v1$/, '');
    const apiKey = process.env[`${prefix}_API_KEY`]!;
    return name.includes('claude')
      ? claude(new Anthropic({ baseURL: base, apiKey }), name)
      : chat(new OpenAI({ baseURL: `${base}/v1`, apiKey }), name);
  };
  const tested = await profile(connect('LLM', model));
  console.log('tested   ', tested);
  let reference: Profile | undefined;
  if (process.env.LLM_REFERENCE_BASE_URL) {
    reference = await profile(connect('LLM_REFERENCE', process.argv[3] ?? model));
    console.log('reference', reference);
  }
  const problems = compare(model, tested, reference);
  console.log(problems.join('\n') || 'Nothing found.');
  process.exitCode = problems.length ? 1 : 0;
}

if (process.argv[1] === import.meta.filename) await main();
