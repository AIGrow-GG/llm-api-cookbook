/**
 * Count the tokens of a prompt before sending it, and say how far to trust the number.
 *
 * LLM_BASE_URL=... LLM_API_KEY=... node count-tokens.ts "some text" [model]
 */
import Anthropic from '@anthropic-ai/sdk';
import OpenAI from 'openai';

export interface Count {
  tokens: number;
  source: 'maker' | 'learned' | 'guess';
}

/** Asks the maker's own endpoint. Without one, estimates from the answers already received. */
export class Counter {
  private tokensPerByte = new Map<string, number>();
  private anthropic: Anthropic;
  private openai: OpenAI;

  constructor(anthropic: Anthropic, openai: OpenAI) {
    this.anthropic = anthropic;
    this.openai = openai;
  }

  async count(model: string, system: string, prompt: string): Promise<Count> {
    try {
      const counted = model.includes('claude')
        ? await this.anthropic.messages.countTokens({ model, system, messages: [{ role: 'user', content: prompt }] })
        : await this.openai.responses.inputTokens.count({ model, instructions: system, input: prompt });
      return { tokens: counted.input_tokens, source: 'maker' };
    } catch (error) {
      const { status } = error as { status?: number };
      if (!status || ![404, 405, 501].includes(status)) throw error; // those three: a gateway without it
    }
    // Bytes and not characters: a Chinese character is one or two tokens, and three bytes.
    const size = Buffer.byteLength(system + prompt);
    const learned = this.tokensPerByte.get(model);
    if (learned !== undefined) return { tokens: Math.round(size * learned), source: 'learned' };
    return { tokens: Math.ceil(size / 3), source: 'guess' };
  }

  /** Call it with the prompt tokens of each answer: cache reads and writes included. */
  learn(model: string, system: string, prompt: string, billed: number): void {
    const ratio = billed / Buffer.byteLength(system + prompt);
    this.tokensPerByte.set(model, 0.7 * (this.tokensPerByte.get(model) ?? ratio) + 0.3 * ratio);
  }
}

/** Leave room for the answer, and more room when the count is an estimate. */
export function fits(count: Count, maxTokens: number, window: number): boolean {
  const margin = { maker: 1.02, learned: 1.15, guess: 1.5 }[count.source];
  return count.tokens * margin + maxTokens <= window;
}

async function main() {
  const text = process.argv[2]!;
  const model = process.argv[3] ?? 'claude-haiku-5-5';
  const base = process.env.LLM_BASE_URL!.replace(/\/+$/, '').replace(/\/v1$/, '');
  const apiKey = process.env.LLM_API_KEY!;
  const counter = new Counter(
    new Anthropic({ baseURL: base, apiKey }),
    new OpenAI({ baseURL: `${base}/v1`, apiKey }),
  );
  console.log(await counter.count(model, 'Answer in one sentence.', text));
}

if (process.argv[1] === import.meta.filename) await main();
