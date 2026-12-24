import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LengthFinishReasonError } from 'openai/error';
import { startStub } from '../../testing/stub.ts';
import { chat, claude, completeItems, ELEMENTS, extractAll } from './structured-output.ts';

const stub = await startStub();
const ALL = Array.from({ length: 40 }, (_, i) => ({ number: i + 1, symbol: `S${i + 1}` }));
const asJson = (items: object[]) => JSON.stringify({ elements: items });
const sides = {
  claude: (maxTokens: number) => claude(stub.anthropic, 'claude-haiku-5-5', ELEMENTS, maxTokens),
  chat: (maxTokens: number) => chat(stub.openai, 'gpt-6-luna', ELEMENTS, maxTokens),
};

for (const [side, make] of Object.entries(sides)) {
  test(`${side}: a cut list goes on from the last whole item`, async () => {
    const whole = completeItems(asJson(ALL).slice(0, 600), 'elements').length;
    await stub.script({ text: asJson(ALL) }, { text: asJson(ALL.slice(whole)) });
    assert.deepEqual(await extractAll(make(150), 'List them.', 'elements'), ALL);
    const log = await stub.log();
    assert.ok(log[1]!.body.messages[0].content.includes(JSON.stringify(ALL[whole - 1])));
  });

  test(`${side}: a refusal is not an empty list`, async () => {
    const no = 'I cannot help with that.';
    await stub.script(side === 'claude' ? { text: no, stop: 'refusal' } : { text: '', refusal: no });
    await assert.rejects(extractAll(make(150), 'List them.', 'elements'), /cannot help/);
  });
}

test('a server that ignores the schema is not an empty list', async () => {
  for (const text of ['Here is your list: H, He, Li.', '{"items": []}', '[]']) {
    await stub.script({ text });
    await assert.rejects(extractAll(sides.chat(150), 'List them.', 'elements'), Error, text);
  }
});

test('gives up when not one item fits', async () => {
  await stub.script({ text: asJson(ALL) });
  await assert.rejects(extractAll(sides.claude(5), 'List them.', 'elements'), /Raise max_tokens/);
  assert.equal((await stub.log()).length, 1);
});

test('completeItems', () => {
  const cases: [string, number][] = [
    ['{"items": [{"a": 1}, {"a": 2}]}', 2],
    ['{"items": [{"a": 1}, {"a": 2', 1],
    ['{"items": [{"a": "}]{"}, {"a": {"b": [1, 2]}}, {"a"', 2], // brackets inside strings, nesting
    ['{"items": [{"a": "\\"}"}, {"a": 2}]}', 2], // an escaped quote
    ['{"items": [{"a": 1}], "other": [{"a": 2}]}', 1], // stops where the array stops
    ['{"type": "items", "tags": ["x"], "items": [{"a": 1}, {"a"', 1], // the name as a value
    ['{"items": [', 0],
    ['{"items"', 0],
    ['', 0],
  ];
  for (const [text, whole] of cases) assert.equal(completeItems(text, 'items').length, whole, text);
});

test('the OpenAI helper throws the partial answer away', async () => {
  await stub.script({ text: asJson(ALL) });
  await assert.rejects(
    stub.openai.chat.completions.parse({
      model: 'gpt-6-luna',
      max_completion_tokens: 150,
      messages: [{ role: 'user', content: 'List them.' }],
      response_format: { type: 'json_schema', json_schema: { name: 'x', strict: true, schema: ELEMENTS } },
    }),
    LengthFinishReasonError,
  );
});
