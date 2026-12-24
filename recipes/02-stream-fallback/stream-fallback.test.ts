import assert from 'node:assert/strict';
import { test } from 'node:test';
import Anthropic from '@anthropic-ai/sdk';
import OpenAI from 'openai';
import { startStub } from '../../testing/stub.ts';
import { chat, claude, type Message, StreamCut, streamWithFallback, trim } from './stream-fallback.ts';

const stub = await startStub();
const QUESTION: Message[] = [{ role: 'user', content: 'Count to six.' }];
const sides = {
  claude: claude(stub.anthropic, 'claude-haiku-5-5'),
  chat: chat(stub.openai, 'gpt-6-luna'),
};
type Side = keyof typeof sides;

async function run(first: Side = 'claude', second: Side = 'chat') {
  const providers = [{ name: 'one', stream: sides[first] }, { name: 'two', stream: sides[second] }];
  let text = '';
  const switched: { reason: string; kept: number }[] = [];
  for await (const event of streamWithFallback(providers, QUESTION)) {
    if (event.type === 'text') text += event.value;
    else switched.push(event);
  }
  return { text, switched };
}

for (const cut of ['clean', 'broken']) {
  for (const [first, second] of [['claude', 'chat'], ['chat', 'claude']] as const) {
    test(`a ${cut} cut of ${first} is finished by ${second}`, async () => {
      await stub.script(
        { text: 'one two three four five six', cut_after: 5, cut },
        { text: 'two three four five six' },
      );
      const { text, switched } = await run(first, second);
      assert.equal(text.split('three').length, 2);
      assert.ok(text.startsWith('one two three') && text.endsWith('four five six'), text);
      assert.equal(switched.length, 1);
      assert.ok(switched[0]!.kept > 0);
      assert.match((await stub.log())[1]!.body.messages[1].content, /^one two three/);
    });
  }
}

test('an error before the first word sends the plain question', async () => {
  await stub.script({ status: 529, error: { type: 'overloaded_error' } }, { text: 'one two' });
  const { text, switched } = await run();
  assert.equal(text, 'one two');
  assert.equal(switched[0]!.kept, 0);
  assert.deepEqual((await stub.log())[1]!.body.messages, QUESTION);
});

test('an error inside the stream', async () => {
  await stub.script({ text: 'one two three four', cut_after: 5, stream_error: 'overloaded_error' }, { text: 'four' });
  const { switched } = await run();
  assert.match(switched[0]!.reason, /overloaded/);
});

test('a spent limit moves on although it is a 400', async () => {
  const message = 'You have reached your specified API usage limits. You will regain access on 2027-01-01.';
  await stub.script({ status: 400, error: { type: 'invalid_request_error', message } }, { text: 'one two' });
  const { text, switched } = await run();
  assert.equal(text, 'one two');
  assert.match(switched[0]!.reason, /usage limits/);
});

test('a wrong request fails at both and the error comes out', async () => {
  const wrong = { status: 400, error: { type: 'invalid_request_error' } };
  await stub.script(wrong, wrong);
  await assert.rejects(run('chat', 'claude'), Anthropic.BadRequestError);
});

test('when the last provider fails too, the error comes out', async () => {
  await stub.script({ text: 'one two three', cut_after: 3 }, { text: 'three four', cut_after: 2 });
  await assert.rejects(run(), StreamCut);
});

test('trim needs a real overlap', () => {
  assert.equal(trim('he said a', 'a cat sat'), 'a cat sat');
  assert.equal(trim('the quick brown fox', 'brown fox jumps'), ' jumps');
});

// What the SDK alone does with a stream that stops early. The Node half of the table in the README.

async function readClaude() {
  let text = '';
  const events = await stub.anthropic.messages.create({
    model: 'claude-haiku-5-5', max_tokens: 99, messages: QUESTION, stream: true,
  });
  for await (const event of events) {
    if (event.type === 'content_block_delta' && event.delta.type === 'text_delta') text += event.delta.text;
  }
  return text;
}

async function readChat() {
  let text = '';
  const chunks = await stub.openai.chat.completions.create({ model: 'gpt-6-luna', messages: QUESTION, stream: true });
  for await (const chunk of chunks) text += chunk.choices[0]?.delta.content ?? '';
  return text;
}

async function readClaudeHelper() {
  const stream = stub.anthropic.messages.stream({ model: 'claude-haiku-5-5', max_tokens: 99, messages: QUESTION });
  return JSON.stringify(await stream.finalMessage());
}

async function readChatHelper() {
  const stream = stub.openai.chat.completions.stream({ model: 'gpt-6-luna', messages: QUESTION });
  return JSON.stringify(await stream.finalChatCompletion());
}

const stop = (how: object) => stub.script({ text: 'one two three four five six', cut_after: 4, ...how });

for (const read of [readClaude, readChat]) {
  test(`${read.name}: no exception when a stream closes early`, async () => {
    await stop({ cut: 'clean' });
    const text = await read();
    assert.ok(text.startsWith('one two') && !text.includes('four'), text);
  });
}

for (const read of [readClaudeHelper, readChatHelper]) {
  test(`${read.name}: an exception when a stream closes early`, async () => {
    await stop({ cut: 'clean' });
    await assert.rejects(read());
  });
}

test('a broken connection is a connection error, and a TypeError in a raw OpenAI stream', async () => {
  for (const [read, kind] of [
    [readClaude, Anthropic.APIConnectionError],
    [readClaudeHelper, Anthropic.APIConnectionError],
    [readChat, TypeError],
    [readChatHelper, OpenAI.OpenAIError],
  ] as const) {
    await stop({ cut: 'broken' });
    await assert.rejects(read(), kind, read.name);
  }
});

test('an error event has no status', async () => {
  for (const read of [readClaude, readClaudeHelper, readChat, readChatHelper]) {
    await stop({ stream_error: 'overloaded_error' });
    await assert.rejects(read(), (error) => {
      assert.ok(error instanceof Anthropic.APIError || error instanceof OpenAI.APIError, read.name);
      assert.equal(error.status, undefined);
      return true;
    });
  }
});
