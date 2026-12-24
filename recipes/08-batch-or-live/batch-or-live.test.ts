import assert from 'node:assert/strict';
import { test } from 'node:test';
import { startStub } from '../../testing/stub.ts';
import { batchChat, batchClaude, compare } from './batch-or-live.ts';

const stub = await startStub();
const OPUS_5_6 = { input: 4, cacheWrite: 5, cacheRead: 0.2, output: 20 }; // list price, 24 December 2026
const PROMPTS = Object.fromEntries(['a', 'b', 'c', 'd', 'e', 'f'].map((name) => [name, 'Hi']));

test('a long shared prompt is cheaper live with a cache', () => {
  const cost = compare({ requests: 1000, shared: 10_000, own: 200, output: 300 }, OPUS_5_6);
  assert.deepEqual(Object.values(cost).map((usd) => usd.toFixed(2)), ['46.80', '8.85', '23.40', '4.42']);
});

test('without a shared part the batch is half', () => {
  const cost = compare({ requests: 1000, shared: 0, own: 2_000, output: 300 }, OPUS_5_6);
  assert.equal(cost['batch, no hit'], cost.live / 2);
});

const sides = {
  claude: () => batchClaude(stub.anthropic, 'claude-haiku-5-5', PROMPTS, { every: 0.01 }),
  chat: () => batchChat(stub.openai, 'gpt-6-luna', PROMPTS, { every: 0.01 }),
};
for (const [side, run] of Object.entries(sides)) {
  test(`${side}: results are matched by name and sorted by what to do next`, async () => {
    await stub.options({ batch_outcomes: { b: 'expired', c: 'errored', d: 'invalid', e: 'cut', f: 'refused' } });
    const out = await run();
    assert.deepEqual(out.done, { a: 'ok' });
    assert.deepEqual(out.sendAgain.sort(), ['b', 'c']);
    assert.equal(out.fixFirst.d, 'invalid');
    assert.match(out.fixFirst.e!, /^ended with (max_tokens|length)$/);
    assert.match(out.fixFirst.f!, /^ended with (refusal|content_filter)$/);
  });
}

test('a refused file is an error and not a list to send again', async () => {
  await stub.options({ batch_refused: true });
  await assert.rejects(sides.chat(), /Line 1 is not JSON/);
});
