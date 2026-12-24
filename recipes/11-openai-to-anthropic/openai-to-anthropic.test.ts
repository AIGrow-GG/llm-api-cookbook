import assert from 'node:assert/strict';
import { test } from 'node:test';
import type OpenAI from 'openai';
import { startStub } from '../../testing/stub.ts';
import cases from './cases.json' with { type: 'json' };
import { toAnthropic, toChatCompletion } from './openai-to-anthropic.ts';

type ChatRequest = OpenAI.ChatCompletionCreateParams;
const stub = await startStub();

for (const { name, openai, anthropic, lost } of cases) {
  test(name, () => {
    const before = JSON.stringify(openai);
    assert.deepEqual(toAnthropic(openai as unknown as ChatRequest), { request: anthropic, lost });
    assert.equal(JSON.stringify(openai), before);
  });
}

test('an unknown content part is an error and not a silent loss', () => {
  const part = { type: 'input_audio' as const, input_audio: { data: '', format: 'wav' as const } };
  assert.throws(() => toAnthropic({ model: 'm', messages: [{ role: 'user', content: [part] }] }), /input_audio/);
});

test('the answer reads like a chat completion', async () => {
  await stub.script({ text: 'Let me look.', tool_calls: [{ name: 'weather', input: { city: 'Turin' } }] });
  const { request } = toAnthropic({
    model: 'claude-haiku-5-5',
    tools: [{ type: 'function', function: { name: 'weather', parameters: { type: 'object' } } }],
    messages: [{ role: 'user', content: 'Turin?' }],
  });
  const completion = toChatCompletion(await stub.anthropic.messages.create({ ...request, stream: false }));
  const choice = completion.choices[0]!;
  assert.deepEqual([choice.finish_reason, choice.message.content], ['tool_calls', 'Let me look.']);
  const call = choice.message.tool_calls![0]!;
  assert.ok(call.type === 'function');
  assert.deepEqual(JSON.parse(call.function.arguments), { city: 'Turin' });
});

test('endings', async () => {
  for (const [stop, finish] of [
    ['end_turn', 'stop'],
    ['max_tokens', 'length'],
    ['model_context_window_exceeded', 'length'],
    ['schema_enforcement_failed', 'length'],
    ['refusal', 'content_filter'],
  ]) {
    await stub.script({ text: 'Hi', stop });
    const { request } = toAnthropic({ model: 'claude-haiku-5-5', messages: [{ role: 'user', content: 'Hi' }] });
    const message = await stub.anthropic.messages.create({ ...request, stream: false });
    assert.equal(toChatCompletion(message).choices[0]!.finish_reason, finish, stop);
  }
});

test('a forced call is reported where the model refuses it', async () => {
  const chat: Omit<ChatRequest, 'model'> = {
    messages: [{ role: 'user', content: 'Turin?' }],
    tools: [{ type: 'function', function: { name: 'weather', parameters: {} } }],
  };
  for (const tool_choice of ['required', { type: 'function', function: { name: 'weather' } }] as const) {
    for (const [model, reported] of [['claude-opus-5-6', ['tool_choice']], ['claude-haiku-5-5', []]] as const) {
      const { request, lost } = toAnthropic({ ...chat, model, tool_choice, stream: false });
      assert.deepEqual(lost, reported);
      assert.deepEqual(request.tools![0], { name: 'weather', input_schema: { type: 'object', properties: {} } });
      await stub.anthropic.messages.create({ ...request, stream: false }); // the stub answers 400 to the wrong one
    }
  }
});

test('what would be refused is an error or reported', () => {
  const message = { role: 'function' as const, name: 'weather', content: '12' };
  assert.throws(() => toAnthropic({ model: 'm', messages: [message] }), /function/);
  const { request, lost } = toAnthropic({ model: 'm', messages: [], stop: ['\n', 'END'] });
  assert.deepEqual([request.stop_sequences, lost], [['END'], ['stop']]);
});
