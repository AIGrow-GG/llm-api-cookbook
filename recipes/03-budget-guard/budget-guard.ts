/**
 * A budget per user that holds when twenty requests arrive together.
 *
 * LLM_BASE_URL=... LLM_API_KEY=... node budget-guard.ts [model]
 */
import { DatabaseSync } from 'node:sqlite';
import Anthropic from '@anthropic-ai/sdk';
import OpenAI from 'openai';

// Amounts are whole millionths of a dollar, because sums of floats drift.
// One statement checks and takes. Two statements would let two requests pass on the same money.
const RESERVE = `
UPDATE budgets SET held = held + :amount
WHERE user_id = :user_id AND spent + held + :amount <= cap`;
const SETTLE = `
UPDATE budgets SET held = held - :held, spent = spent + :actual WHERE user_id = :user_id`;

export class OverBudget extends Error {}

/** USD per million tokens, which is also millionths of a dollar per token. */
export interface Price {
  input: number;
  output: number;
}

export const costOf = (price: Price, inputTokens: number, outputTokens: number) =>
  Math.ceil(inputTokens * price.input + outputTokens * price.output);

export class Budget {
  private db: DatabaseSync;

  constructor(path = ':memory:') {
    this.db = new DatabaseSync(path, { timeout: 5000 }); // wait for another process to finish writing
    this.db.exec(
      'CREATE TABLE IF NOT EXISTS budgets (user_id TEXT PRIMARY KEY, cap INTEGER NOT NULL,' +
        ' spent INTEGER NOT NULL DEFAULT 0, held INTEGER NOT NULL DEFAULT 0)',
    );
  }

  allow(userId: string, usd: number): void {
    this.db
      .prepare(
        'INSERT INTO budgets (user_id, cap) VALUES (:user_id, :cap)' +
          ' ON CONFLICT (user_id) DO UPDATE SET cap = excluded.cap',
      )
      .run({ user_id: userId, cap: Math.round(usd * 1e6) });
  }

  spent(userId: string): number {
    const row = this.db.prepare('SELECT spent FROM budgets WHERE user_id = :user_id').get({ user_id: userId });
    return Number(row?.spent) / 1e6;
  }

  /** Hold the worst case, run the request, then charge what it really cost. */
  async spend<T>(userId: string, worst: number, run: () => Promise<{ value: T; actual: number }>): Promise<T> {
    if (this.db.prepare(RESERVE).run({ user_id: userId, amount: worst }).changes === 0) {
      throw new OverBudget(`${userId} cannot spend up to $${(worst / 1e6).toFixed(6)} more`);
    }
    let actual = worst; // no usage came back: assume the worst
    try {
      const done = await run();
      actual = done.actual;
      return done.value;
    } catch (error) {
      const { status = 0 } = error as { status?: number };
      // Refused before an answer started. After a 500 or a 504, who knows.
      if ((status >= 400 && status < 500) || status === 529) actual = 0;
      throw error;
    } finally {
      this.db.prepare(SETTLE).run({ user_id: userId, held: worst, actual });
    }
  }
}

export type Call = (
  prompt: string,
  maxTokens: number,
) => Promise<{ text: string; inputTokens: number; outputTokens: number }>;

export function claude(client: Anthropic, model: string): Call {
  return async (prompt, maxTokens) => {
    const message = await client.messages.create(
      { model, max_tokens: maxTokens, messages: [{ role: 'user', content: prompt }] },
      { maxRetries: 0 }, // one hold pays for one request
    );
    const text = message.content.map((block) => (block.type === 'text' ? block.text : '')).join('');
    return { text, inputTokens: message.usage.input_tokens, outputTokens: message.usage.output_tokens };
  };
}

export function chat(client: OpenAI, model: string): Call {
  return async (prompt, maxTokens) => {
    const answer = await client.chat.completions.create(
      { model, max_completion_tokens: maxTokens, messages: [{ role: 'user', content: prompt }] },
      { maxRetries: 0 },
    );
    return {
      text: answer.choices[0]?.message.content ?? '',
      inputTokens: answer.usage!.prompt_tokens,
      outputTokens: answer.usage!.completion_tokens,
    };
  };
}

export function ask(budget: Budget, userId: string, call: Call, price: Price, prompt: string, maxTokens: number) {
  // No token is shorter than a byte, so this is never too low, in any language. Recipe 09 comes closer.
  const worst = costOf(price, Buffer.byteLength(prompt) + 50, maxTokens);
  return budget.spend(userId, worst, async () => {
    const { text, inputTokens, outputTokens } = await call(prompt, maxTokens);
    return { value: text, actual: costOf(price, inputTokens, outputTokens) };
  });
}

async function main() {
  const model = process.argv[2] ?? 'claude-haiku-5-5';
  const base = process.env.LLM_BASE_URL!.replace(/\/+$/, '').replace(/\/v1$/, '');
  const apiKey = process.env.LLM_API_KEY!;
  const call = model.includes('claude')
    ? claude(new Anthropic({ baseURL: base, apiKey }), model)
    : chat(new OpenAI({ baseURL: `${base}/v1`, apiKey }), model);
  const budget = new Budget();
  const price: Price = { input: 0.1, output: 0.5 }; // put your model's prices here
  budget.allow('ada', 0.0006);
  for (let number = 1; number <= 5; number++) {
    try {
      console.log(await ask(budget, 'ada', call, price, `Name river number ${number} of Europe by length.`, 500));
    } catch (error) {
      if (!(error instanceof OverBudget)) throw error;
      console.log('Refused:', error.message);
    }
    console.log(`  spent $${budget.spent('ada').toFixed(6)}`);
  }
}

if (process.argv[1] === import.meta.filename) await main();
