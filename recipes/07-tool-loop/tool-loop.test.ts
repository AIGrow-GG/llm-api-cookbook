import assert from 'node:assert/strict';
import { test } from 'node:test';
import { startStub } from '../../testing/stub.ts';
import { runChat, runClaude, StopRule, type Tool } from './tool-loop.ts';

const stub = await startStub();
const weather = (run: Tool['run'] = () => '12 degrees'): Tool => ({
  name: 'weather',
  description: 'Current weather in a city.',
  parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
  run,
});
const call = (city: string, more = {}) => ({ tool_calls: [{ name: 'weather', input: { city } }], ...more });
const sides = {
  claude: (tool: Tool, rule?: StopRule) => runClaude(stub.anthropic, 'claude-haiku-5-5', [tool], 'Weather?', rule),
  chat: (tool: Tool, rule?: StopRule) => runChat(stub.openai, 'gpt-6-luna', [tool], 'Weather?', rule),
};

for (const [side, loop] of Object.entries(sides)) {
  test(`${side}: a normal run`, async () => {
    await stub.script(call('Turin'), { text: '12 degrees in Turin.' });
    const { text, stoppedBy, requests } = await loop(weather());
    assert.deepEqual([text, stoppedBy, requests], ['12 degrees in Turin.', undefined, 2]);
  });

  test(`${side}: the same call again and again`, async () => {
    let ran = 0;
    await stub.script(call('Turin'), call('Turin'), call('Turin'), { text: 'I could not find out.' });
    const { text, stoppedBy, requests } = await loop(weather(() => `Try again ${++ran}.`));
    assert.equal(text, 'I could not find out.');
    assert.match(stoppedBy!, /same call 3 times/);
    assert.deepEqual([requests, ran], [4, 2]);
    const last = (await stub.log()).at(-1)!.body.tool_choice;
    assert.deepEqual(last, side === 'claude' ? { type: 'none' } : 'none');
  });

  test(`${side}: different calls stop at the request limit`, async () => {
    await stub.script(...[1, 2, 3, 4, 5].map((n) => call(`City ${n}`)), { text: 'Enough.' });
    const { text, stoppedBy, requests } = await loop(weather(), new StopRule({ maxRequests: 5 }));
    assert.deepEqual([text, stoppedBy, requests], ['Enough.', '5 requests', 6]);
  });

  test(`${side}: stops at the token limit`, async () => {
    await stub.script(call('Turin', { extra_prompt_tokens: 900 }), { text: 'Enough.' });
    const { text, stoppedBy, requests } = await loop(weather(), new StopRule({ maxTokens: 500 }));
    assert.deepEqual([text, stoppedBy, requests], ['Enough.', '500 tokens', 2]);
  });

  test(`${side}: parallel calls are all answered`, async () => {
    const two = ['Turin', 'Milan'].map((city) => ({ name: 'weather', input: { city } }));
    await stub.script({ tool_calls: two }, { text: 'Both 12.' });
    await loop(weather());
    const messages: any[] = (await stub.log())[1]!.body.messages;
    if (side === 'claude') assert.deepEqual(messages.at(-1).content.map((b: any) => b.type), ['tool_result', 'tool_result']);
    else assert.deepEqual(messages.slice(-2).map((message) => message.role), ['tool', 'tool']);
  });

  test(`${side}: a tool that fails is told to the model`, async () => {
    await stub.script(call('Atlantis'), { text: 'That city does not exist.' });
    await loop(weather(() => { throw new RangeError('no such city'); }));
    assert.match(JSON.stringify((await stub.log())[1]!.body.messages), /RangeError: no such city/);
  });

  test(`${side}: a call cut at max_tokens is not run`, async () => {
    await stub.script(call('Tur', { stop: side === 'claude' ? 'max_tokens' : 'length' }));
    const { stoppedBy } = await loop(weather(() => assert.fail('it ran')));
    assert.match(stoppedBy!, /max_tokens|length/);
  });
}
