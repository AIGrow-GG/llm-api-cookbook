/**
 * Turn an OpenAI Chat Completions request into an Anthropic Messages request, and say what got lost.
 *
 * LLM_BASE_URL=... LLM_API_KEY=... node openai-to-anthropic.ts [claude model]
 */
import Anthropic from '@anthropic-ai/sdk';
import type OpenAI from 'openai';

type ChatRequest = OpenAI.ChatCompletionCreateParams;
type ChatFunction = OpenAI.FunctionDefinition;
type Block = Anthropic.ContentBlockParam;

// These answer 400 to a forced tool call (Anthropic's list, December 2026). Others accept it.
const NO_FORCED_TOOLS = /(opus|sonnet)-5[.-][56]|(fable|mythos)-5[.-][12]/;
// Same meaning, same name.
const KEPT = ['model', 'stream'];
// Handled below under another name or shape.
const TRANSLATED = [
  'messages', 'tools', 'tool_choice', 'parallel_tool_calls', 'max_tokens', 'max_completion_tokens',
  'stop', 'response_format', 'stream_options',
];

/**
 * The Messages request, and the names of the parameters that have no place in it.
 *
 * temperature and top_p are among them on purpose: Claude 4.7 and later answer 400 to most values.
 */
export function toAnthropic(request: ChatRequest, defaultMaxTokens = 4096) {
  const system: string[] = [];
  const messages: { role: 'user' | 'assistant'; content: Block[] }[] = [];
  for (const message of request.messages) {
    if (message.role === 'system' || message.role === 'developer') {
      system.push(textOf(message.content));
    } else if (message.role === 'tool') {
      const block: Block = {
        type: 'tool_result',
        tool_use_id: message.tool_call_id,
        content: textOf(message.content),
      };
      const previous = messages.at(-1);
      // Results of parallel calls are separate messages there, and one single message here.
      if (previous?.role === 'user' && previous.content.at(-1)?.type === 'tool_result') previous.content.push(block);
      else messages.push({ role: 'user', content: [block] });
    } else if (message.role === 'user' || message.role === 'assistant') {
      const content = asParts(message.content).map(toBlock);
      for (const call of (message.role === 'assistant' && message.tool_calls) || []) {
        if (call.type !== 'function') throw new Error(`No translation for a tool call of type ${call.type}`);
        const { name, arguments: text } = call.function;
        const input = JSON.parse(text || '{}'); // a string there, an object here
        content.push({ type: 'tool_use', id: call.id, name, input });
      }
      messages.push({ role: message.role, content });
    } else throw new Error(`No translation for a message with role ${message.role}`);
  }

  const out = {
    model: request.model,
    // Anthropic refuses a request without a limit.
    max_tokens: request.max_completion_tokens || request.max_tokens || defaultMaxTokens,
    messages,
  } as Anthropic.MessageCreateParams;
  if (typeof request.stream === 'boolean') out.stream = request.stream;
  if (system.length) out.system = system.join('\n\n');
  const lost = Object.keys(request).filter((name) => !KEPT.includes(name) && !TRANSLATED.includes(name));
  if (request.tools?.length) {
    out.tools = request.tools.map((tool) => {
      if (tool.type !== 'function') throw new Error(`No translation for a tool of type ${tool.type}`);
      return toTool(tool.function);
    });
    let choice = toToolChoice(request.tool_choice ?? 'auto');
    if (['any', 'tool'].includes(choice.type) && NO_FORCED_TOOLS.test(request.model)) {
      choice = { type: 'auto' }; // ask for the tool in the prompt, and check that it was called
      lost.push('tool_choice');
    }
    if (request.parallel_tool_calls === false && choice.type !== 'none') choice.disable_parallel_tool_use = true;
    out.tool_choice = choice;
  }
  if (request.stop) {
    const stops = [request.stop].flat();
    out.stop_sequences = stops.filter((text) => text.trim()); // white space alone is refused
    if (out.stop_sequences.length < stops.length) lost.push('stop');
  }
  const format = request.response_format;
  if (format?.type === 'json_schema') {
    out.output_config = { format: { type: 'json_schema', schema: format.json_schema.schema ?? {} } };
  } else if (format && format.type !== 'text') lost.push('response_format'); // json_object: give a schema instead
  return { request: out, lost };
}

type Part = OpenAI.ChatCompletionContentPart | OpenAI.ChatCompletionContentPartRefusal;

function asParts(content: string | Part[] | null | undefined): Part[] {
  if (!content) return [];
  return typeof content === 'string' ? [{ type: 'text', text: content }] : content;
}

const textOf = (content: string | Part[]) =>
  asParts(content).map((part) => (part.type === 'text' ? part.text : '')).join('');

function toBlock(part: Part): Block {
  if (part.type === 'text') return { type: 'text', text: part.text };
  if (part.type === 'image_url') {
    const { url } = part.image_url;
    const inline = /^data:([^;]+);base64,(.+)$/s.exec(url);
    if (!inline) return { type: 'image', source: { type: 'url', url } };
    const media_type = inline[1] as Anthropic.Base64ImageSource['media_type'];
    return { type: 'image', source: { type: 'base64', media_type, data: inline[2]! } };
  }
  throw new Error(`No translation for a content part of type ${part.type}`);
}

function toTool({ name, description, parameters, strict }: ChatFunction): Anthropic.Tool {
  const tool: Anthropic.Tool = {
    name,
    input_schema: { type: 'object', properties: {}, ...parameters } as Anthropic.Tool.InputSchema,
  };
  if (description !== undefined) tool.description = description;
  if (typeof strict === 'boolean') tool.strict = strict;
  return tool;
}

function toToolChoice(choice: OpenAI.ChatCompletionToolChoiceOption): Anthropic.ToolChoice {
  if (choice === 'required') return { type: 'any' };
  if (choice === 'auto' || choice === 'none') return { type: choice };
  if (choice.type === 'function') return { type: 'tool', name: choice.function.name };
  throw new Error(`No translation for tool_choice ${choice.type}`);
}

// Any other ending becomes "length": max_tokens, a full window, a broken schema, a paused turn.
const FINISH: Record<string, OpenAI.ChatCompletion.Choice['finish_reason']> = {
  end_turn: 'stop',
  stop_sequence: 'stop',
  tool_use: 'tool_calls',
  refusal: 'content_filter',
};

/** A Messages answer as the object that code written for Chat Completions reads. */
export function toChatCompletion(message: Anthropic.Message): OpenAI.ChatCompletion {
  const { usage } = message;
  const read = usage.cache_read_input_tokens ?? 0;
  const written = usage.cache_creation_input_tokens ?? 0;
  const prompt = usage.input_tokens + read + written; // input_tokens leaves out what the cache handled
  const calls = message.content
    .filter((block) => block.type === 'tool_use')
    .map((block) => ({
      id: block.id,
      type: 'function' as const,
      function: { name: block.name, arguments: JSON.stringify(block.input) },
    }));
  return {
    id: message.id,
    object: 'chat.completion',
    created: Math.floor(Date.now() / 1000),
    model: message.model,
    choices: [
      {
        index: 0,
        message: {
          role: 'assistant',
          refusal: null,
          content: message.content.map((block) => (block.type === 'text' ? block.text : '')).join('') || null,
          ...(calls.length ? { tool_calls: calls } : {}),
        },
        finish_reason: FINISH[message.stop_reason ?? ''] ?? 'length',
        logprobs: null,
      },
    ],
    usage: {
      prompt_tokens: prompt,
      completion_tokens: usage.output_tokens,
      total_tokens: prompt + usage.output_tokens,
      prompt_tokens_details: { cached_tokens: read, cache_write_tokens: written },
    },
  };
}

async function main() {
  const model = process.argv[2] ?? 'claude-haiku-5-5';
  const base = process.env.LLM_BASE_URL!.replace(/\/+$/, '').replace(/\/v1$/, '');
  const { request, lost } = toAnthropic({
    model,
    temperature: 0.2,
    messages: [
      { role: 'system', content: 'Answer in five words at most.' },
      { role: 'user', content: 'What is the capital of Slovenia?' },
    ],
  });
  console.log('Left out:', lost);
  const client = new Anthropic({ baseURL: base, apiKey: process.env.LLM_API_KEY! });
  const message = await client.messages.create({ ...request, stream: false });
  console.log(JSON.stringify(toChatCompletion(message), null, 2));
}

if (process.argv[1] === import.meta.filename) await main();
