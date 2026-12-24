import assert from 'node:assert/strict';
import { test } from 'node:test';
import { startStub } from '../../testing/stub.ts';
import { chat, claude, compare, profile, QUESTIONS, sameName } from './model-check.ts';

const stub = await startStub();
const RIGHT = Object.values(QUESTIONS).map((text) => ({ text }));
const WRONG = RIGHT.map(() => ({ text: '7' }));

async function check(steps: object[], side = 'claude') {
  const model = side === 'claude' ? 'claude-opus-5-6' : 'gpt-6.2-sol';
  const ask = side === 'claude' ? claude(stub.anthropic, model) : chat(stub.openai, model);
  await stub.script(...RIGHT);
  const reference = await profile(ask);
  await stub.script(...steps);
  return compare(model, await profile(ask), reference);
}

test('the same model twice', async () => {
  assert.deepEqual(await check(RIGHT, 'claude'), []);
  assert.deepEqual(await check(RIGHT, 'chat'), []);
});

test('another name in the answer', async () => {
  const found = await check(RIGHT.map((step) => ({ ...step, model: 'claude-haiku-5-5' })));
  assert.deepEqual(found, ['asked for claude-opus-5-6, answered by claude-haiku-5-5']);
});

test('text added in front of the prompt', async () => {
  const found = await check(RIGHT.map((step) => ({ ...step, extra_prompt_tokens: 812 })));
  assert.deepEqual(found, ['+812 tokens on every prompt: text added or removed before the model']);
});

test('another tokenizer', async () => {
  const found = await check(RIGHT.map((step, n) => ({ ...step, extra_prompt_tokens: n })));
  assert.match(found[0]!, /another tokenizer/);
});

test('a smaller model under the same name shows only in the answers', async () => {
  const found = await check(WRONG);
  assert.equal(found.length, 1);
  assert.match(found[0]!, /0 right answers against 4/);
});

test('sameName', () => {
  assert.ok(sameName('claude-opus-5.6', 'claude-opus-5-6'));
  assert.ok(sameName('claude-haiku-4-5', 'claude-haiku-4-5-20251001'));
  assert.ok(sameName('gpt-6.2-sol', 'openai/gpt-6.2-sol-2026-11-02'));
  assert.ok(!sameName('claude-opus-5-6', 'claude-opus-5-5'));
});
