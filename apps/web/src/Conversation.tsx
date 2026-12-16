import type { Evidence, Message, Run, RunEvent } from './services/api';

// Render a small Markdown subset into JSX. HTML and link targets are always text.
function inline(text: string) {
  return text.split(/(\*\*[^*\n]+\*\*|`[^`\n]+`)/g).map((part, index) => {
    if (part.startsWith('**') && part.endsWith('**')) return <strong key={index}>{part.slice(2, -2)}</strong>;
    if (part.startsWith('`') && part.endsWith('`')) return <code key={index}>{part.slice(1, -1)}</code>;
    return part;
  });
}

function AnswerText({ text }: { text: string }) {
  return text.trim().split(/\n\s*\n/).map((block, index) => {
    const lines = block.split('\n');
    if (lines.every((line) => /^\s*[-*] /.test(line))) {
      return <ul key={index}>{lines.map((line, item) => <li key={item}>{inline(line.replace(/^\s*[-*] /, ''))}</li>)}</ul>;
    }
    if (lines.every((line) => /^\s*\d+\. /.test(line))) {
      return <ol key={index}>{lines.map((line, item) => <li key={item}>{inline(line.replace(/^\s*\d+\. /, ''))}</li>)}</ol>;
    }
    return <p className="message-text" key={index}>{inline(block.replace(/^#{1,6} /gm, ''))}</p>;
  });
}

function Sources({ sources }: { sources: Evidence[] }) {
  if (!sources.length) return null;
  return <details className="sources">
    <summary>Sources ({sources.length})</summary>
    <ol>{sources.map((item) => <li key={item.id}>
      <details>
        <summary>{item.section}{item.page ? `, page ${item.page}` : ''}</summary>
        <p>{item.source}</p>
        <blockquote className="evidence-text">{item.text}</blockquote>
      </details>
    </li>)}</ol>
  </details>;
}

export function ConversationMessage({ message, inspect, inspectDisabled }: {
  message: Message; inspect: (id: string) => void; inspectDisabled: boolean;
}) {
  return <li className={`message ${message.role}`}>
    <article aria-label={message.role === 'user' ? 'You' : 'ToothPic'}>
      {message.role === 'user'
        ? <p className="message-text">{message.content}</p>
        : <><AnswerText text={message.content} /><Sources sources={message.sources} /></>}
      {message.role === 'user' && <button className="inspect-button" type="button" disabled={inspectDisabled}
        onClick={() => inspect(message.run_id)}>
        Inspect run
      </button>}
    </article>
  </li>;
}

export function RunInspector({ run, events, pending, open, onOpen }: {
  run: Run | null; events: RunEvent[]; pending: boolean; open: boolean; onOpen: (open: boolean) => void;
}) {
  const trace = run?.events ?? events;
  if (!trace.length && !pending && !run) return null;
  const metrics = run?.metrics;
  return <details className="inspector" open={open} onToggle={(event) => onOpen(event.currentTarget.open)}>
    <summary>Run inspector</summary>
    <dl>
      <dt>Status</dt><dd>{run?.status ?? 'running'}</dd>
      {metrics && <>
        <dt>Duration</dt><dd>{metrics.duration_ms.toLocaleString()} ms</dd>
        {metrics.prompt_tokens !== null && <>
          <dt>Tokens{metrics.usage_complete ? '' : ' (partial)'}</dt>
          <dd>{metrics.prompt_tokens} input / {metrics.completion_tokens} output</dd>
        </>}
        {metrics.estimated_cost_usd !== null && <>
          <dt>Estimated cost</dt><dd>US${metrics.estimated_cost_usd.toFixed(6)} ({metrics.pricing_source})</dd>
        </>}
      </>}
    </dl>
    {run?.error && <p>{run.error.message}</p>}
    <ol className="trace">{trace.map((event, index) => <li key={index}>
      <details>
        <summary>{event.type}{event.payload.name ? ` · ${event.payload.name}` : ''}</summary>
        <pre>{JSON.stringify(event.payload, null, 2)}</pre>
      </details>
    </li>)}</ol>
  </details>;
}
