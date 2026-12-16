import { useRef } from 'react';
import { ConversationMessage, RunInspector } from './Conversation';
import { useWorkspace } from './useWorkspace';

function App() {
  const { sessions, session, input, setInput, pending, stopping, locked, notice, draft, events,
    run, inspectorOpen, setInspectorOpen, create, open, deleteCurrent, attach, detach, inspect,
    submit, stop,
  } = useWorkspace();
  const fileInput = useRef<HTMLInputElement>(null);
  const report = session?.report;

  return <>
    <header className="topbar"><h1>ToothPic</h1></header>
    <div className="workspace">
      <nav aria-label="Conversations" className="sidebar">
        <button type="button" disabled={locked} onClick={create}>New conversation</button>
        <ul>{sessions.map((item) => <li key={item.id}>
          <button type="button" className="session-button" aria-current={session?.id === item.id ? 'true' : undefined}
            disabled={locked} onClick={() => void open(item.id)}>{item.title}</button>
        </li>)}</ul>
      </nav>

      <main>
        <div className="conversation-header">
          <h2>{session?.title ?? 'Conversation'}</h2>
          {session && <button type="button" disabled={locked} onClick={() => void deleteCurrent()}>Delete</button>}
        </div>
        <ol className="messages" aria-label="Messages">
          {session?.messages.map((message) => <ConversationMessage key={message.id} message={message}
            inspect={inspect} inspectDisabled={pending} />)}
          {pending && <li className="message assistant" aria-label="ToothPic response in progress">
            {draft ? <p className="message-text">{draft.replace(/\[\[[^\]]*(?:\]\]|$)/g, '')}</p>
              : <p role="status">Working…</p>}
          </li>}
        </ol>
        <form className="composer" onSubmit={submit}>
          {notice && <p className={notice.error ? 'error' : ''} role={notice.error ? 'alert' : 'status'}>{notice.text}</p>}
          <textarea aria-label="Message" placeholder="Ask a dental question" rows={3} maxLength={3000}
            value={input} onChange={(event) => setInput(event.target.value)} disabled={locked} />
          <div className="actions">
            <input ref={fileInput} hidden type="file" accept="application/pdf,.pdf" onChange={(event) => {
              const file = event.currentTarget.files?.[0];
              event.currentTarget.value = '';
              if (file) void attach(file);
            }} />
            <button type="button" disabled={locked} onClick={() => fileInput.current?.click()}>{report ? 'Replace PDF' : 'Attach PDF'}</button>
            {pending ? <button key="stop" type="button" disabled={stopping} onClick={(event) => {
              event.preventDefault();
              void stop();
            }}>Stop</button>
              : <button key="send" type="submit" className="primary" disabled={locked || !input.trim()}>Send</button>}
          </div>
        </form>
      </main>

      <aside className="context" aria-label="Patient context">
        {report && <section>
          <div className="context-header">
            <h2>Attached report</h2>
            <button type="button" disabled={locked} onClick={detach}>Remove</button>
          </div>
          <ul>{report.findings.map((finding, index) => <li key={index}>{finding.text} <span>· p. {finding.page}</span></li>)}</ul>
        </section>}
        <RunInspector run={run} events={events} pending={pending} open={inspectorOpen} onOpen={setInspectorOpen} />
      </aside>
    </div>
  </>;
}

export default App;
