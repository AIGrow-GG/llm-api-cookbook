/** Starts stub/server.py for a test file and talks to it. Needs python3, nothing else. */
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { after, beforeEach } from 'node:test';
import Anthropic from '@anthropic-ai/sdk';
import OpenAI from 'openai';

export interface Entry {
  path: string;
  body: any;
  status: number;
  sent: number;
  usage: any;
  finished?: boolean;
  client_left_after?: number;
}

export async function startStub() {
  const server = new URL('../stub/server.py', import.meta.url).pathname;
  const child = spawn('python3', [decodeURIComponent(server), '--with-parent'], {
    stdio: ['pipe', 'pipe', 'inherit'],
  });
  const [line] = (await once(child.stdout, 'data')) as [Buffer];
  const address = line.toString().trim();

  const post = async (path: string, body: unknown) => {
    await fetch(`${address}/_stub/${path}`, { method: 'POST', body: JSON.stringify(body) });
  };
  const reset = () => post('reset', {});
  beforeEach(reset);
  after(() => child.kill());

  return {
    address,
    anthropic: new Anthropic({ baseURL: address, apiKey: 'stub', maxRetries: 0 }),
    openai: new OpenAI({ baseURL: `${address}/v1`, apiKey: 'stub', maxRetries: 0 }),
    reset,
    /** What the next answers will be, in order. After the last one the stub answers "ok". */
    script: (...steps: object[]) => post('script', steps),
    options: (options: object) => post('options', options),
    /** Every request received since the last reset. */
    log: async (): Promise<Entry[]> => (await fetch(`${address}/_stub/log`)).json() as Promise<Entry[]>,
  };
}

export type Stub = Awaited<ReturnType<typeof startStub>>;
