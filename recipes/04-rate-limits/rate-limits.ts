/**
 * Read a 429, a 529 and an error inside a stream, then decide whether to wait.
 *
 * LLM_BASE_URL=... LLM_API_KEY=... node rate-limits.ts [model]
 */
import { setTimeout as pause } from 'node:timers/promises';
import Anthropic from '@anthropic-ai/sdk';
import OpenAI from 'openai';

export type Kind = 'rate_limit' | 'ramp' | 'no_credit' | 'overloaded' | 'server' | 'auth' | 'request' | 'network';

export interface Verdict {
  kind: Kind;
  retry: boolean;
  /** Seconds the server asked for, undefined when it did not say. */
  wait: number | undefined;
}

// These arrive as a 429 and stay until someone pays or raises a limit. Waiting does nothing.
const NO_CREDIT = [
  'credit_balance_exhausted',
  'insufficient_quota',
  'organization_spend_limit_exceeded',
  'organization_usage_limit_exceeded',
  'project_spend_limit_exceeded',
  'api_key_spend_limit_exceeded',
  'enforced_spend_limit_reached',
];
const RAMP = ['slow_down', 'ramp_limit_exceeded']; // under the limit, but growing too fast
const OVERLOADED = ['overloaded_error', 'server_is_overloaded', 'service_unavailable_error'];
const SERVER = ['api_error', 'server_error', 'timeout_error'];
// Anthropic: the limit you set yourself arrives as a 400, and only its message says so.
const OWN_LIMIT = 'You have reached your specified';
const WAITING_HELPS: Kind[] = ['rate_limit', 'ramp', 'overloaded', 'server', 'network'];

export function readError(status: number | undefined, headers: Headers, body: unknown): Verdict {
  const outer = (typeof body === 'object' && body !== null ? body : {}) as Record<string, any>;
  const error = (typeof outer.error === 'object' && outer.error !== null ? outer.error : outer) as Record<string, any>;
  const names = [error.code, error.type, error.details?.error_code];
  const named = (list: string[]) => names.some((name) => list.includes(name));

  let kind: Kind;
  if (named(NO_CREDIT) || status === 402 || String(error.message).startsWith(OWN_LIMIT)) kind = 'no_credit';
  else if (named(RAMP)) kind = 'ramp';
  else if (status === 429 || named(['rate_limit_error'])) kind = 'rate_limit';
  // Inside a stream the status is missing or a useless 200, so the name decides.
  else if (named(OVERLOADED) || status === 503 || status === 529) kind = 'overloaded';
  else if (status === 401 || status === 403) kind = 'auth';
  else if (status === 408 || status === 409 || (status ?? 0) >= 500 || named(SERVER)) kind = 'server';
  else if (status === undefined && names.every((name) => !name)) kind = 'network';
  else kind = 'request';
  const retry = WAITING_HELPS.includes(kind) && headers.get('x-should-retry') !== 'false';
  return { kind, retry, wait: askedWait(headers) };
}

/** retry-after-ms, then retry-after in seconds, then retry-after as a date. */
export function askedWait(headers: Headers): number | undefined {
  for (const [name, unit] of [['retry-after-ms', 1000], ['retry-after', 1]] as const) {
    const value = headers.get(name)?.trim();
    const seconds = value ? Number(value) / unit : NaN;
    if (Number.isFinite(seconds) && seconds >= 0) return seconds;
  }
  const date = Date.parse(headers.get('retry-after') ?? '');
  return Number.isNaN(date) ? undefined : Math.max(0, (date - Date.now()) / 1000);
}

/** The same for an exception of either SDK. */
export function verdictOf(error: unknown): Verdict {
  const { status, headers, error: body } = error as { status?: number; headers?: Headers; error?: unknown };
  return readError(status, headers ?? new Headers(), body);
}

/** Use it with a client made with maxRetries: 0, or the SDK retries on its own underneath. */
export async function callWithRetry<T>(
  send: () => Promise<T>,
  { deadline = 60, attempts = 5, sleep = (seconds: number): Promise<unknown> => pause(seconds * 1000) } = {},
): Promise<T> {
  const started = performance.now();
  for (let attempt = 1; ; attempt++) {
    try {
      return await send();
    } catch (error) {
      const stopped = error instanceof Anthropic.APIUserAbortError || error instanceof OpenAI.APIUserAbortError;
      const fromApi = error instanceof Anthropic.APIError || error instanceof OpenAI.APIError;
      if (stopped || !fromApi) throw error;
      const verdict = verdictOf(error);
      const backoff = Math.min(8, 0.5 * 2 ** (attempt - 1)) * (0.75 + Math.random() / 4);
      const wait = Math.max(verdict.wait ?? 0, backoff);
      const tooLate = (performance.now() - started) / 1000 + wait > deadline;
      if (!verdict.retry || tooLate || attempt === attempts) throw error;
      await sleep(wait);
    }
  }
}

async function main() {
  const model = process.argv[2] ?? 'claude-haiku-5-5';
  const base = process.env.LLM_BASE_URL!.replace(/\/+$/, '').replace(/\/v1$/, '');
  const settings = { apiKey: process.env.LLM_API_KEY!, maxRetries: 0 };
  const messages = [{ role: 'user' as const, content: 'Say hello.' }];
  const claude = new Anthropic({ ...settings, baseURL: base });
  const gpt = new OpenAI({ ...settings, baseURL: `${base}/v1` });
  const send = async (): Promise<unknown> =>
    model.includes('claude')
      ? claude.messages.create({ model, max_tokens: 500, messages })
      : gpt.chat.completions.create({ model, messages });
  try {
    console.log(await callWithRetry(send));
  } catch (error) {
    console.error(verdictOf(error), String(error));
    process.exitCode = 1;
  }
}

if (process.argv[1] === import.meta.filename) await main();
