import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtemp } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import Anthropic from '@anthropic-ai/sdk';
import { startStub } from '../../testing/stub.ts';
import { ask, Budget, chat, claude, OverBudget } from './budget-guard.ts';

const stub = await startStub();
const PRICE = { input: 2, output: 10 };
const PROMPT = 'p'.repeat(100); // worst case with maxTokens 100: 150 * 2 + 100 * 10 = 1,300 millionths of a dollar

const outcome = (job: Promise<unknown>) =>
  job.then(
    () => 'answered',
    (error) => {
      if (error instanceof OverBudget) return 'refused';
      throw error;
    },
  );

test('twenty requests at once on money for five', async () => {
  await stub.options({ delay: 0.4 });
  const budget = new Budget();
  const call = claude(stub.anthropic, 'claude-haiku-5-5');
  budget.allow('ada', 5 * 0.0013);
  const results = await Promise.all(
    Array.from({ length: 20 }, () => outcome(ask(budget, 'ada', call, PRICE, PROMPT, 100))),
  );
  assert.equal(results.filter((result) => result === 'answered').length, 5);
  assert.equal((await stub.log()).length, 5);
  assert.equal(budget.spent('ada').toFixed(6), '0.000300');
});

test('the usual check lets all twenty through', async () => {
  await stub.options({ delay: 0.4 });
  const call = claude(stub.anthropic, 'claude-haiku-5-5');
  const cap = 5 * 60;
  let spent = 0;
  const guarded = async () => {
    if (spent + 60 > cap) throw new OverBudget();
    await call(PROMPT, 100);
    spent += 60;
  };
  await Promise.all(Array.from({ length: 20 }, guarded));
  assert.equal(spent, 4 * cap);
});

test('users do not share money', async () => {
  const budget = new Budget();
  const call = chat(stub.openai, 'gpt-6-luna');
  budget.allow('ada', 0.0013);
  budget.allow('bob', 0.0001);
  assert.equal(await ask(budget, 'ada', call, PRICE, PROMPT, 100), 'ok');
  await assert.rejects(ask(budget, 'bob', call, PRICE, PROMPT, 100), OverBudget);
  await assert.rejects(ask(budget, 'a stranger', call, PRICE, PROMPT, 100), OverBudget);
});

test('a refused request costs nothing and a lost one costs the worst', async () => {
  const budget = new Budget();
  budget.allow('ada', 1);
  await stub.script({ status: 529, error: { type: 'overloaded_error' } });
  await assert.rejects(ask(budget, 'ada', claude(stub.anthropic, 'claude-haiku-5-5'), PRICE, PROMPT, 100), {
    status: 529,
  });
  assert.equal(budget.spent('ada'), 0);
  const lost = () => Promise.reject(new Error('timeout'));
  await assert.rejects(ask(budget, 'ada', lost, PRICE, PROMPT, 100), /timeout/);
  assert.equal(budget.spent('ada'), 0.0013);
});

test('a gateway timeout costs the worst and is sent once', async () => {
  for (const call of [claude(stub.anthropic, 'claude-haiku-5-5'), chat(stub.openai, 'gpt-6-luna')]) {
    await stub.reset();
    await stub.script(...Array(3).fill({ status: 504, error: { type: 'timeout_error' } }));
    const budget = new Budget();
    budget.allow('ada', 1);
    await assert.rejects(ask(budget, 'ada', call, PRICE, PROMPT, 100), { status: 504 });
    assert.equal((await stub.log()).length, 1);
    assert.equal(budget.spent('ada'), 0.0013);
  }
});

test('the SDK default of two retries does not send twice on one hold', async () => {
  const client = new Anthropic({ baseURL: stub.address, apiKey: 'stub' });
  await stub.script({ status: 529, error: { type: 'overloaded_error' } });
  const budget = new Budget();
  budget.allow('ada', 1);
  await assert.rejects(ask(budget, 'ada', claude(client, 'claude-haiku-5-5'), PRICE, PROMPT, 100), { status: 529 });
  assert.equal((await stub.log()).length, 1);
});

test('two processes can share one file', async () => {
  const path = join(await mkdtemp(join(tmpdir(), 'budget-')), 'budget.db');
  const budget = new Budget(path);
  budget.allow('ada', 1);
  const other = `import { DatabaseSync } from 'node:sqlite';
    const db = new DatabaseSync(${JSON.stringify(path)});
    db.exec('BEGIN IMMEDIATE'); console.log('locked'); setTimeout(() => db.exec('COMMIT'), 500);`;
  const child = spawn(process.execPath, ['--input-type=module', '-e', other], { stdio: ['ignore', 'pipe', 'inherit'] });
  await once(child.stdout, 'data');
  assert.equal(await ask(budget, 'ada', claude(stub.anthropic, 'claude-haiku-5-5'), PRICE, PROMPT, 100), 'ok');
});
