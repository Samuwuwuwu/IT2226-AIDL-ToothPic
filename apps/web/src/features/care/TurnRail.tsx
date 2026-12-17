import { useLayoutEffect, useRef } from 'react';
import type { Message } from '../../services/api';
import { keyboardPunctuation } from '../../styles/copy';
import styles from './Care.module.css';

export function TurnRail({ turns, current, onJump }: {
  turns: readonly Message[]; current?: string; onJump: (id: string) => void;
}) {
  const rail = useRef<HTMLElement>(null);
  const selected = useRef<HTMLButtonElement>(null);
  useLayoutEffect(() => {
    const viewport = rail.current;
    const marker = selected.current;
    if (!viewport || !marker || viewport.contains(document.activeElement)) return;
    const top = marker.offsetTop;
    const bottom = top + marker.offsetHeight;
    if (top < viewport.scrollTop) viewport.scrollTop = top;
    else if (bottom > viewport.scrollTop + viewport.clientHeight) viewport.scrollTop = bottom - viewport.clientHeight;
  }, [current, turns.length]);

  if (turns.length < 2) return null;
  return <nav ref={rail} className={styles.turnRail} aria-label="Conversation turns" onKeyDown={(event) => {
    const { key, currentTarget, target } = event;
    if (key !== 'ArrowUp' && key !== 'ArrowDown' && key !== 'Home' && key !== 'End') return;
    const buttons = Array.from(currentTarget.querySelectorAll('button'));
    const index = buttons.findIndex((button) => button === target);
    if (index === -1) return;
    event.preventDefault();
    const next = key === 'Home' ? 0 : key === 'End' ? buttons.length - 1 :
      Math.max(0, Math.min(buttons.length - 1, index + (key === 'ArrowUp' ? -1 : 1)));
    buttons[next]?.focus();
  }}>
    <ol>{turns.map(({ run_id: id, content }, index) => {
      const prompt = keyboardPunctuation(content).trim().replace(/\s+/g, ' ');
      const label = 'Turn ' + (index + 1) + ': ' + (prompt.length > 76 ? prompt.slice(0, 73) + '...' : prompt);
      const active = id === current;
      return <li key={id}>
        <button type="button" ref={active ? selected : undefined} title={label} aria-label={label}
          aria-current={active ? 'step' : undefined} aria-controls={'care-turn-' + id}
          tabIndex={active || (!current && index === 0) ? 0 : -1} onClick={() => onJump(id)}>
          <span aria-hidden />
        </button>
      </li>;
    })}</ol>
  </nav>;
}
