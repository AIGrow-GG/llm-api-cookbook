/**
 * A tool loop that always ends, and ends with an answer.
 *
 * LLM_BASE_URL=... LLM_API_KEY=... node tool-loop.ts [model]
 */
import Anthropic from '@anthropic-ai/sdk';
import OpenAI from 'openai';

type Arguments = Record<string, unknown>;

export interface Tool {
  name: string;
  description: string;
  parameters: Anthropic.Tool.InputSchema;
  run: (input: Arguments) => string | Promise<string>;
}

export interface Outcome {
  text: string;
  /** Undefined when the model finished on its own. */
  stoppedBy: string | undefined;
  requests: number;
  tokens: number;
}

export class StopRule {
  requests = 0;
  tokens = 0;
  reason: string | undefined;
  private seen = new Map<string, number>();
  private limits: { maxRequests: number; maxTokens: number; maxSameCall: number };

  constructor({ maxRequests = 12, maxTokens = 100_000, maxSameCall = 2 } = {}) {
    this.limits = { maxRequests, maxTokens, maxSameCall };
  }

  count(tokens: number): void {
    this.requests += 1;
    this.tokens += tokens;
    if (this.requests >= this.limits.maxRequests) this.reason = `${this.limits.maxRequests} requests`;
    else if (this.tokens >= this.limits.maxTokens) this.reason = `${this.limits.maxTokens} tokens`;
  }

  /** The result of a call, and whether it is an error. A failure goes back to the model as text. */
  async run(tools: Tool[], name: string, input: Arguments): Promise<{ result: string; failed: boolean }> {
    const call = `${name} ${JSON.stringify(Object.entries(input).sort(([a], [b]) => (a < b ? -1 : 1)))}`;
    const times = (this.seen.get(call) ?? 0) + 1;
    this.seen.set(call, times);
    if (times > this.limits.maxSameCall) {
      this.reason ??= `the same call ${times} times: ${call}`;
      return { result: 'You already made this exact call. Its result has not changed.', failed: true };
    }
    const tool = tools.find((candidate) => candidate.name === name);
    if (!tool) return { result: `There is no tool called ${name}.`, failed: true };
    try {
      return { result: await tool.run(input), failed: false };
    } catch (error) {
      return { result: String(error), failed: true };
    }
  }
}

const unfinished = (stop: string | null) =>
  stop && !['end_turn', 'stop', 'stop_sequence'].includes(stop) ? stop : undefined;

export async function runClaude(client: Anthropic, model: string, tools: Tool[], prompt: string, rule = new StopRule()): Promise<Outcome> {
  const messages: Anthropic.MessageParam[] = [{ role: 'user', content: prompt }];
  const specs = tools.map(({ name, description, parameters }) => ({ name, description, input_schema: parameters }));
  for (;;) {
    const message = await client.messages.create({
      model,
      max_tokens: 4000,
      tools: specs,
      // Out of budget: one last request in which the model may only write.
      tool_choice: { type: rule.reason ? 'none' : 'auto' },
      messages,
    });
    const stoppedBy = rule.reason;
    rule.count(message.usage.input_tokens + message.usage.output_tokens);
    const calls = message.content.filter((block) => block.type === 'tool_use');
    // Cut at max_tokens, the arguments of the last call may be half written: do not run them.
    if (stoppedBy || message.stop_reason !== 'tool_use' || !calls.length) {
      const text = message.content.map((block) => (block.type === 'text' ? block.text : '')).join('');
      return { text, stoppedBy: stoppedBy ?? unfinished(message.stop_reason), requests: rule.requests, tokens: rule.tokens };
    }
    const results: Anthropic.ToolResultBlockParam[] = [];
    for (const call of calls) {
      const { result, failed } = await rule.run(tools, call.name, call.input as Arguments);
      results.push({ type: 'tool_result', tool_use_id: call.id, content: result, is_error: failed });
    }
    messages.push({ role: 'assistant', content: message.content });
    messages.push({ role: 'user', content: results }); // all of them, in one message, and nothing else
  }
}

export async function runChat(client: OpenAI, model: string, tools: Tool[], prompt: string, rule = new StopRule()): Promise<Outcome> {
  const messages: OpenAI.ChatCompletionMessageParam[] = [{ role: 'user', content: prompt }];
  const specs = tools.map(({ name, description, parameters }) => ({
    type: 'function' as const,
    function: { name, description, parameters: { ...parameters } },
  }));
  for (;;) {
    const completion = await client.chat.completions.create({
      model,
      tools: specs,
      tool_choice: rule.reason ? 'none' : 'auto',
      messages,
    });
    const stoppedBy = rule.reason;
    rule.count(completion.usage?.total_tokens ?? 0);
    const { message, finish_reason } = completion.choices[0]!;
    const calls = message.tool_calls?.filter((call) => call.type === 'function') ?? [];
    if (stoppedBy || finish_reason === 'length' || !calls.length) {
      return {
        text: message.content ?? '',
        stoppedBy: stoppedBy ?? unfinished(finish_reason),
        requests: rule.requests,
        tokens: rule.tokens,
      };
    }
    messages.push(message);
    for (const call of calls) {
      let content: string;
      try {
        const input = JSON.parse(call.function.arguments || '{}') as Arguments;
        content = (await rule.run(tools, call.function.name, input)).result;
      } catch (error) {
        content = `The arguments are not JSON: ${error}`;
      }
      messages.push({ role: 'tool', tool_call_id: call.id, content });
    }
  }
}

async function main() {
  const model = process.argv[2] ?? 'claude-haiku-5-5';
  const base = process.env.LLM_BASE_URL!.replace(/\/+$/, '').replace(/\/v1$/, '');
  const apiKey = process.env.LLM_API_KEY!;
  // A tool that never has the answer: the classic way into an endless loop.
  const weather: Tool = {
    name: 'weather',
    description: 'Current weather in a city.',
    parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
    run: () => 'Still loading, try again.',
  };
  const prompt = 'What is the weather in Turin? Use the tool until it answers.';
  console.log(
    model.includes('claude')
      ? await runClaude(new Anthropic({ baseURL: base, apiKey }), model, [weather], prompt)
      : await runChat(new OpenAI({ baseURL: `${base}/v1`, apiKey }), model, [weather], prompt),
  );
}

if (process.argv[1] === import.meta.filename) await main();
