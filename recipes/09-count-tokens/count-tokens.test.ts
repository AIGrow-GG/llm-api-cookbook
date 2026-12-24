import assert from 'node:assert/strict';
import { test } from 'node:test';
import { startStub } from '../../testing/stub.ts';
import { Counter, fits } from './count-tokens.ts';

const stub = await startStub();

for (const model of ['claude-haiku-5-5', 'gpt-6-luna']) {
  test(`${model}: asks the maker`, async () => {
    const counter = new Counter(stub.anthropic, stub.openai);
    assert.deepEqual(await counter.count(model, 's'.repeat(40), 'p'.repeat(400)), { tokens: 110, source: 'maker' });
  });

  test(`${model}: without the endpoint it guesses, then learns`, async () => {
    await stub.options({ count_endpoints: false });
    const counter = new Counter(stub.anthropic, stub.openai);
    const prompt = 'p'.repeat(400);
    assert.deepEqual(await counter.count(model, '', prompt), { tokens: 134, source: 'guess' });
    counter.learn(model, '', prompt, 100);
    assert.deepEqual(await counter.count(model, '', prompt + prompt), { tokens: 200, source: 'learned' });
  });
}

test('fits leaves more room for a guess', () => {
  assert.equal(fits({ tokens: 90_000, source: 'maker' }, 8_000, 100_000), true);
  assert.equal(fits({ tokens: 90_000, source: 'learned' }, 8_000, 100_000), false);
  assert.equal(fits({ tokens: 70_000, source: 'guess' }, 8_000, 100_000), false);
});
