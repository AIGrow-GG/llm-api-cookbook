/**
 * Many questions on one long document, with the document paid in full once.
 *
 * LLM_BASE_URL=... LLM_API_KEY=... node long-documents.ts document.txt [model]
 */
import { readFile } from 'node:fs/promises';
import Anthropic from '@anthropic-ai/sdk';
import OpenAI from 'openai';

export interface Reply {
  text: string;
  /** Input tokens billed at the input rate or at the cache write rate. */
  fullPrice: number;
  /** Input tokens billed at the cache read rate. */
  fromCache: number;
  /** False when the answer stopped at a limit. */
  whole: boolean;
}
export type Ask = (question: string) => Promise<Reply>;

export function claude(client: Anthropic, model: string, document: string): Ask {
  return async (question) => {
    const message = await client.messages.create({
      model,
      max_tokens: 4000,
      messages: [
        {
          role: 'user',
          content: [
            {
              // the document first, with the marker on it
              type: 'document',
              source: { type: 'text', media_type: 'text/plain', data: document },
              cache_control: { type: 'ephemeral' },
            },
            { type: 'text', text: question }, // what changes, after it
          ],
        },
      ],
    });
    const { usage } = message;
    return {
      text: message.content.map((block) => (block.type === 'text' ? block.text : '')).join(''),
      fullPrice: usage.input_tokens + (usage.cache_creation_input_tokens ?? 0),
      fromCache: usage.cache_read_input_tokens ?? 0,
      whole: message.stop_reason === 'end_turn',
    };
  };
}

export function chat(client: OpenAI, model: string, document: string): Ask {
  let marked = true;
  const ask: Ask = async (question) => {
    const sent = marked;
    let completion: OpenAI.ChatCompletion;
    try {
      completion = await client.chat.completions.create({
        model,
        messages: [
          {
            role: 'user',
            content: [
              { type: 'text', text: document, ...(sent && { prompt_cache_breakpoint: { mode: 'explicit' } }) },
              { type: 'text', text: question },
            ],
          },
        ],
      });
    } catch (error) {
      if (!sent || !(error instanceof OpenAI.APIError && error.message.includes('prompt_cache_breakpoint'))) throw error;
      marked = false; // refused here, by an older model or by the server: what is left is its own cache
      return ask(question);
    }
    const fromCache = completion.usage?.prompt_tokens_details?.cached_tokens ?? 0;
    return {
      text: completion.choices[0]?.message.content ?? '',
      fullPrice: (completion.usage?.prompt_tokens ?? 0) - fromCache,
      fromCache,
      whole: completion.choices[0]?.finish_reason === 'stop',
    };
  };
  return ask;
}

/**
 * One question alone, then the others together.
 *
 * The cache can be read only once the first answer has started. Send them all at the same
 * moment and every one of them pays for the whole document.
 */
export async function askAll(ask: Ask, questions: string[], atOnce = 8): Promise<Reply[]> {
  const replies: Reply[] = [];
  const answer = async (index: number) => {
    replies[index] = await ask(questions[index]!);
  };
  if (questions.length) await answer(0);
  let next = 1;
  const worker = async () => {
    while (next < questions.length) await answer(next++);
  };
  await Promise.all(Array.from({ length: atOnce }, worker));
  return replies;
}

async function main() {
  const document = await readFile(process.argv[2]!, 'utf8');
  const model = process.argv[3] ?? 'claude-haiku-5-5';
  const base = process.env.LLM_BASE_URL!.replace(/\/+$/, '').replace(/\/v1$/, '');
  const apiKey = process.env.LLM_API_KEY!;
  const ask = model.includes('claude')
    ? claude(new Anthropic({ baseURL: base, apiKey }), model, document)
    : chat(new OpenAI({ baseURL: `${base}/v1`, apiKey }), model, document);
  const questions = ['What is it about?', 'Which dates does it name?', 'Who is it for?', 'What is missing?'];
  for (const [index, reply] of (await askAll(ask, questions)).entries()) {
    console.log(`${questions[index]} [${reply.fullPrice} at full price, ${reply.fromCache} from the cache]`);
    console.log(`  ${reply.text}${reply.whole ? '' : ' [cut]'}\n`);
  }
}

if (process.argv[1] === import.meta.filename) await main();
