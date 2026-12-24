import assert from 'node:assert/strict';
import { test } from 'node:test';
import OpenAI from 'openai';
import { startStub } from '../../testing/stub.ts';
import { askAll, chat, claude } from './long-documents.ts';

const stub = await startStub();
const DOCUMENT = 'word '.repeat(16_000); // 20,000 stub tokens
const QUESTIONS = Array.from({ length: 8 }, (_, n) => `Question ${n}?`);
const sides = {
  claude: claude(stub.anthropic, 'claude-opus-5-6', DOCUMENT),
  chat: chat(stub.openai, 'gpt-6.2-sol', DOCUMENT),
};

for (const [side, ask] of Object.entries(sides)) {
  test(`${side}: the document is paid in full once`, async () => {
    await stub.options({ delay: 0.2 });
    const replies = await askAll(ask, QUESTIONS);
    assert.deepEqual(replies.map((reply) => reply.fromCache > 19_000), [false, ...Array(7).fill(true)]);
  });

  test(`${side}: all at once pays for it every time`, async () => {
    await stub.options({ delay: 0.4 });
    const replies = await Promise.all(QUESTIONS.map(ask));
    assert.ok(replies.every((reply) => reply.fromCache === 0));
  });
}

test('an older model refuses the marker and caches by itself', async () => {
  const replies = await askAll(chat(stub.openai, 'gpt-5.5', DOCUMENT), QUESTIONS);
  assert.deepEqual(replies.map((reply) => reply.fromCache > 19_000), [false, ...Array(7).fill(true)]);
  assert.deepEqual((await stub.log()).map((entry) => entry.status), [400, ...Array(8).fill(200)]);
});

test('a server that refuses the marker of a new model', async () => {
  await stub.options({ cache_breakpoints: false });
  const ask = chat(stub.openai, 'gpt-6-luna', DOCUMENT);
  const replies = await Promise.all(QUESTIONS.map(ask)); // each one may be refused, none may fail
  assert.ok([...replies, await ask('Another?')].every((reply) => reply.whole && reply.fromCache === 0));
});

test('another refusal is an error', async () => {
  await stub.script({ status: 400, error: { type: 'invalid_request_error', message: 'Too long.' } });
  await assert.rejects(chat(stub.openai, 'gpt-6-luna', DOCUMENT)('Hi?'), OpenAI.BadRequestError);
  assert.equal((await stub.log()).length, 1);
});

test('no questions, no requests', async () => {
  assert.deepEqual(await askAll(sides.claude, []), []);
  assert.equal((await stub.log()).length, 0);
});

test('a cut answer says so', async () => {
  for (const ask of Object.values(sides)) {
    await stub.script({ text: 'half an', stop: 'length' }, { text: 'a whole one' });
    assert.deepEqual((await askAll(ask, QUESTIONS.slice(0, 2))).map((reply) => reply.whole), [false, true]);
  }
});
