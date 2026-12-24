import assert from 'node:assert/strict';
import { test } from 'node:test';
import { setTimeout as pause } from 'node:timers/promises';
import Anthropic from '@anthropic-ai/sdk';
import OpenAI from 'openai';
import { startStub } from '../../testing/stub.ts';
import { askedWait, callWithRetry, readError, verdictOf } from './rate-limits.ts';

const stub = await startStub();
const HELLO = [{ role: 'user' as const, content: 'Hi' }];
const body = (type: string, code?: string) => ({ error: { type, code } });
const detail = (error_code: string) => ({ error: { type: 'rate_limit_error', details: { error_code } } });

const OWN_LIMIT = {
  error: {
    type: 'invalid_request_error',
    message: 'You have reached your specified API usage limits. You will regain access on 2027-01-01.',
  },
};

test('readError', () => {
  const cases: [number | undefined, Record<string, string>, unknown, string, boolean][] = [
    [429, { 'retry-after': '7' }, body('rate_limit_error'), 'rate_limit', true],
    [429, {}, detail('ramp_limit_exceeded'), 'ramp', true],
    [429, {}, body('rate_limit_error', 'slow_down'), 'ramp', true],
    [429, {}, detail('enforced_spend_limit_reached'), 'no_credit', false],
    [429, {}, body('insufficient_quota', 'credit_balance_exhausted'), 'no_credit', false],
    [402, {}, body('billing_error'), 'no_credit', false],
    [400, {}, OWN_LIMIT, 'no_credit', false],
    [429, {}, { error: { code: 429, details: [{ reason: 'x' }] } }, 'rate_limit', true],
    [undefined, {}, body('timeout_error'), 'server', true], // inside a stream
    [529, {}, body('overloaded_error'), 'overloaded', true],
    [503, {}, body('service_unavailable_error', 'server_is_overloaded'), 'overloaded', true],
    [503, { 'x-should-retry': 'false' }, body('service_unavailable_error'), 'overloaded', false],
    [undefined, {}, body('overloaded_error'), 'overloaded', true], // inside a stream
    [500, {}, body('api_error'), 'server', true],
    [400, {}, body('invalid_request_error'), 'request', false],
    [401, {}, body('authentication_error'), 'auth', false],
    [undefined, {}, undefined, 'network', true],
    [502, {}, '<html>Bad gateway</html>', 'server', true],
  ];
  for (const [status, headers, payload, kind, retry] of cases) {
    const verdict = readError(status, new Headers(headers), payload);
    assert.deepEqual([verdict.kind, verdict.retry], [kind, retry], JSON.stringify([status, payload]));
  }
});

test('askedWait', () => {
  const wait = (headers: Record<string, string>) => askedWait(new Headers(headers));
  assert.equal(wait({ 'retry-after': '7' }), 7);
  assert.equal(wait({ 'retry-after-ms': '1500', 'retry-after': '2' }), 1.5);
  assert.equal(wait({ 'retry-after-ms': 'soon', 'retry-after': '2' }), 2);
  assert.equal(wait({}), undefined);
  assert.equal(wait({ 'retry-after': 'later' }), undefined);
  const date = wait({ 'retry-after': new Date(Date.now() + 30_000).toUTCString() })!;
  assert.ok(date > 28 && date <= 30, String(date));
});

const senders = {
  anthropic: (maxRetries = 0) => {
    const client = new Anthropic({ baseURL: stub.address, apiKey: 'stub', maxRetries });
    return async (signal?: AbortSignal): Promise<unknown> =>
      client.messages.create({ model: 'claude-haiku-5-5', max_tokens: 9, messages: HELLO }, { signal });
  },
  openai: (maxRetries = 0) => {
    const client = new OpenAI({ baseURL: `${stub.address}/v1`, apiKey: 'stub', maxRetries });
    return async (signal?: AbortSignal): Promise<unknown> =>
      client.chat.completions.create({ model: 'gpt-6-luna', messages: HELLO }, { signal });
  },
};
const noCredit = { status: 429, ...body('insufficient_quota', 'credit_balance_exhausted') };
const inAnHour = { status: 429, headers: { 'retry-after': '3600' }, ...body('rate_limit_error') };

test('gives up after the last attempt', async () => {
  await stub.script(...Array(9).fill({ status: 529, ...body('overloaded_error') }));
  await assert.rejects(callWithRetry(() => senders.anthropic()(), { attempts: 3, sleep: async () => {} }));
  assert.equal((await stub.log()).length, 3);
});

test('gives up when the time already spent leaves no room for the wait', async () => {
  await stub.script(...Array(9).fill({ status: 529, ...body('overloaded_error') }));
  const sleep = () => pause(700);
  await assert.rejects(callWithRetry(() => senders.anthropic()(), { deadline: 1.2, sleep }));
  assert.equal((await stub.log()).length, 2);
});

test('a request the caller stopped is not sent again', async () => {
  for (const make of Object.values(senders)) {
    await stub.reset();
    await stub.script({ delay: 2 });
    await assert.rejects(callWithRetry(() => make()(AbortSignal.timeout(100))));
    assert.equal((await stub.log()).length, 1);
  }
});

for (const [name, make] of Object.entries(senders)) {
  test(`${name}: waits as long as asked, then succeeds`, async () => {
    await stub.script({ ...inAnHour, headers: { 'retry-after': '9' } });
    const waits: number[] = [];
    await callWithRetry(() => make()(), { sleep: async (seconds) => waits.push(seconds) });
    assert.deepEqual(waits, [9]);
    assert.equal((await stub.log()).length, 2);
  });

  test(`${name}: does not wait for credit or past the deadline`, async () => {
    for (const step of [noCredit, inAnHour]) {
      await stub.reset();
      await stub.script(step);
      const sleep = () => assert.fail('it waited');
      await assert.rejects(callWithRetry(() => make()(), { sleep }), { status: 429 });
      assert.equal((await stub.log()).length, 1);
    }
  });

  test(`${name}: the SDK alone asks three times when there is no credit`, async () => {
    await stub.script(...Array(5).fill(noCredit));
    await assert.rejects(make(2)(), { status: 429 });
    assert.equal((await stub.log()).length, 3);
  });
}

test('a retry-after of one hour: @anthropic-ai/sdk goes to sleep for it', async () => {
  await stub.script(...Array(5).fill(inAnHour));
  const stop = new AbortController();
  const request = senders.anthropic(2)(stop.signal).then(() => 'ended', () => 'ended');
  assert.equal(await Promise.race([request, pause(2000, 'asleep')]), 'asleep');
  assert.equal((await stub.log()).length, 1);
  stop.abort();
});

test('a retry-after of one hour: openai ignores it and asks again within seconds', async () => {
  await stub.script(...Array(5).fill(inAnHour));
  const started = performance.now();
  await assert.rejects(senders.openai(2)(), { status: 429 });
  assert.equal((await stub.log()).length, 3);
  assert.ok(performance.now() - started < 5000);
});

test('an overload inside a stream is recognised', async () => {
  await stub.script({ text: 'one two three', cut_after: 3, stream_error: 'overloaded_error' });
  const read = async () => {
    const events = await stub.anthropic.messages.create({
      model: 'claude-haiku-5-5', max_tokens: 9, messages: HELLO, stream: true,
    });
    for await (const _ of events);
  };
  await assert.rejects(read(), (error) => {
    assert.deepEqual(verdictOf(error), { kind: 'overloaded', retry: true, wait: undefined });
    return true;
  });
});
