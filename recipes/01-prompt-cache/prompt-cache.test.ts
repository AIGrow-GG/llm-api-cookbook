import assert from 'node:assert/strict';
import { test } from 'node:test';
import type Anthropic from '@anthropic-ai/sdk';
import { startStub } from '../../testing/stub.ts';
import { askChat, askClaude, CacheMeter, markHistory, type Price } from './prompt-cache.ts';

const stub = await startStub();
const OPUS_5_6: Price = { plain: 4, write: 5, read: 0.2 }; // list price, 24 December 2026
const STABLE = 'x'.repeat(36_000); // 9,000 stub tokens
const clock = (number: number) => `It is 10:00:0${number}. The user is Ada.`;

test('marker after the part that never changes', async () => {
  const meter = new CacheMeter();
  for (let n = 0; n < 10; n++) {
    meter.add((await askClaude(stub.anthropic, 'claude-opus-5-6', STABLE, clock(n), 'Hi?')).usage);
  }
  assert.deepEqual([meter.requests, meter.hits, meter.written, meter.read], [10, 9, 9_000, 81_000]);
  assert.equal(meter.cost(OPUS_5_6).toFixed(4), '0.0616');
  assert.equal(meter.costWithoutCache(OPUS_5_6).toFixed(4), '0.3604');
});

test('marker after a part that changes costs more than no cache', async () => {
  const meter = new CacheMeter();
  for (let n = 0; n < 10; n++) {
    meter.add((await askClaude(stub.anthropic, 'claude-opus-5-6', clock(n) + STABLE, '', 'Hi?')).usage);
  }
  assert.deepEqual([meter.hits, meter.written], [0, 90_080]);
  assert.equal(meter.cost(OPUS_5_6).toFixed(4), '0.4504');
});

test('OpenAI breakpoint', async () => {
  const meter = new CacheMeter();
  for (let n = 0; n < 10; n++) {
    meter.add((await askChat(stub.openai, 'gpt-6.2-sol', STABLE, clock(n), 'Hi?')).usage);
  }
  assert.equal(meter.hits, 9);
});

test('an agent that adds more than 20 blocks', async () => {
  const talk = (blocks: number): Anthropic.MessageParam[] =>
    Array.from({ length: blocks }, (_, n) => ({ role: 'user', content: `note ${n}: ${'y'.repeat(400)}` }));
  const hit = async (messages: Anthropic.MessageParam[]) => {
    const message = await stub.anthropic.messages.create({ model: 'claude-opus-5-6', max_tokens: 10, messages });
    return (message.usage.cache_read_input_tokens ?? 0) > 0;
  };
  assert.equal(await hit(markHistory(talk(10), 0)), false);
  assert.equal(await hit(markHistory(talk(35), 0)), false); // only the new end is marked
  await stub.reset();
  assert.equal(await hit(markHistory(talk(10), 0)), false);
  assert.equal(await hit(markHistory(talk(35), 10)), true);
});

test('markHistory leaves the original alone', () => {
  const messages: Anthropic.MessageParam[] = [{ role: 'user', content: 'one' }];
  markHistory(messages, 1);
  assert.deepEqual(messages, [{ role: 'user', content: 'one' }]);
});
