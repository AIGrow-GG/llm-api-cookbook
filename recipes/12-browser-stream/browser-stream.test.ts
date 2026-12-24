import assert from 'node:assert/strict';
import { once } from 'node:events';
import { request } from 'node:http';
import { type AddressInfo, connect } from 'node:net';
import { after, test } from 'node:test';
import { setTimeout as pause } from 'node:timers/promises';
import { startStub } from '../../testing/stub.ts';
import { chatText, claudeText, makeServer } from './browser-stream.ts';

const stub = await startStub();
const sides = {
  claude: claudeText(stub.anthropic, 'claude-haiku-5-5'),
  chat: chatText(stub.openai, 'gpt-6-luna'),
};

function events(raw: string): [string, unknown][] {
  const blocks = raw.split('\n\n').filter((block) => block.startsWith('event: '));
  return blocks.map((block) => {
    const [event, data] = block.split('\n') as [string, string];
    return [event.slice(7), JSON.parse(data.slice(6))];
  });
}

for (const [side, open] of Object.entries(sides)) {
  const server = await makeServer(open, 0.1);
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  after(() => server.close());
  const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/`;
  const headers = { 'content-type': 'application/json' };
  const ask = (signal: AbortSignal | null = null, body = '{"prompt": "Hi"}') =>
    fetch(url, { method: 'POST', headers, body, signal });

  test(`${side}: text arrives whole, with its line breaks`, async () => {
    await stub.script({ text: 'one\n\ntwo three' });
    const response = await ask();
    assert.equal(response.headers.get('x-accel-buffering'), 'no');
    assert.match(response.headers.get('cache-control')!, /no-transform/);
    const received = events(await response.text());
    const text = received.filter(([event]) => event === 'text').map(([, data]) => data).join('');
    assert.equal(text, 'one\n\ntwo three');
    assert.deepEqual(received.at(-1), ['done', null]);
  });

  test(`${side}: a silent model does not leave the line silent`, async () => {
    await stub.script({ text: 'one two', chunk_delay: 0.25 });
    assert.match(await (await ask()).text(), /: still here/);
  });

  test(`${side}: a cut answer is not shown as finished`, async () => {
    await stub.script({ text: 'one two three four', cut_after: 4 });
    const received = events(await (await ask()).text());
    assert.deepEqual(received.at(-1), ['failed', 'The answer stopped early (connection closed).']);
  });

  test(`${side}: another site cannot use the key`, async () => {
    assert.equal((await fetch(url, { method: 'POST', body: '{"prompt": "Hi"}' })).status, 403); // text/plain
    const foreign = request(url, { method: 'POST', headers: { ...headers, host: 'evil.example' } });
    foreign.end('{"prompt": "Hi"}');
    const [response] = await once(foreign, 'response');
    assert.equal(response.statusCode, 403);
    response.resume();
    assert.deepEqual(await stub.log(), []);
  });

  test(`${side}: neither is an answer that ran into the token limit`, async () => {
    await stub.script({ text: 'one two', stop: 'length' });
    const [event, message] = events(await (await ask()).text()).at(-1)!;
    assert.equal(event, 'failed');
    assert.match(String(message), /max_tokens|length/);
  });

  test(`${side}: the line is not silent before the answer starts either`, async () => {
    await stub.script({ text: 'one', delay: 1 });
    const started = performance.now();
    const reader = (await ask()).body!.getReader();
    assert.match(Buffer.from((await reader.read()).value!).toString(), /still here/);
    assert.ok(performance.now() - started < 800);
    await reader.cancel();
  });

  test(`${side}: an error before the first word reaches the page`, async () => {
    await stub.script({ status: 529, error: { type: 'overloaded_error' } });
    assert.deepEqual(events(await (await ask()).text()), [['failed', 'The answer stopped early. Try again.']]);
  });

  test(`${side}: a bad request is a 400 and the server lives on`, async () => {
    for (const body of ['not json', '[]', '{}', 'null', '']) {
      assert.equal((await ask(null, body)).status, 400, body);
    }
    const half = connect(Number(new URL(url).port), '127.0.0.1'); // leaves in the middle of the upload
    half.write('POST / HTTP/1.1\r\nhost: localhost\r\ncontent-length: 99\r\n\r\n{"pro', () => half.destroy());
    await once(half, 'close');
    assert.deepEqual(events(await (await ask()).text()).at(-1), ['done', null]);
  });

  const moments = { 'while it writes': { chunk_delay: 0.03 }, 'while it is silent': { chunk_delay: 5 }, 'before it starts': { delay: 5 } };
  for (const [moment, step] of Object.entries(moments)) {
    test(`${side}: closing the tab hangs up on the model ${moment}`, async () => {
      await stub.script({ text: 'word '.repeat(200), ...step });
      const tab = new AbortController();
      const response = await ask(tab.signal);
      await response.body!.getReader().read();
      await pause(300);
      tab.abort();
      const deadline = performance.now() + 1500;
      while ((await stub.log())[0]!.client_left_after === undefined && performance.now() < deadline) await pause(50);
      assert.ok((await stub.log())[0]!.client_left_after! < 40); // of about 200 pieces
    });
  }
}
