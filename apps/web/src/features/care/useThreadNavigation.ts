import { useCallback, useLayoutEffect, useRef, useState } from 'react';
import type { RefObject } from 'react';
import type { Message } from '../../services/api';

type RailState = { current: string | undefined; behind: boolean };
const initial: RailState = { current: undefined, behind: false };
const followDistance = 72;

export function useThreadNavigation(key: string, ready: boolean, messages: readonly Message[],
  streamedText: string, status: string, positions: RefObject<Map<string, number>>) {
  const thread = useRef<HTMLDivElement>(null);
  const transcript = useRef<HTMLOListElement>(null);
  const following = useRef(true);
  const frame = useRef(0);
  const [rail, setRail] = useState(initial);

  const measure = useCallback(() => {
    const viewport = thread.current;
    if (!viewport) return;
    const { clientHeight, scrollHeight, scrollTop } = viewport;
    const behind = scrollHeight - clientHeight - scrollTop > followDistance;
    following.current = !behind;
    positions.current.set(key, scrollTop);
    const turns = transcript.current?.querySelectorAll<HTMLElement>('[data-turn]');
    let current: string | undefined;
    if (turns?.length) {
      if (!behind) {
        current = turns[turns.length - 1].dataset.turn;
      } else {
        const readingLine = scrollTop + Math.min(clientHeight * .2, 64);
        let start = 0;
        let end = turns.length - 1;
        while (start < end) {
          const middle = Math.ceil((start + end) / 2);
          if (turns[middle].offsetTop <= readingLine) start = middle;
          else end = middle - 1;
        }
        current = turns[start].dataset.turn;
      }
    }
    setRail((previous) => previous.behind === behind && previous.current === current ? previous : { current, behind });
  }, [key, positions]);

  const queueMeasure = useCallback(() => {
    if (frame.current) return;
    frame.current = requestAnimationFrame(() => { frame.current = 0; measure(); });
  }, [measure]);

  function trackScroll() {
    const viewport = thread.current;
    if (!viewport) return;
    following.current = viewport.scrollHeight - viewport.clientHeight - viewport.scrollTop <= followDistance;
    queueMeasure();
  }

  useLayoutEffect(() => {
    const viewport = thread.current;
    const content = transcript.current;
    if (!viewport || !content || !ready) return;
    viewport.scrollTop = positions.current.get(key) ?? viewport.scrollHeight;
    measure();
    const observer = new ResizeObserver(() => {
      if (following.current) viewport.scrollTop = viewport.scrollHeight;
      queueMeasure();
    });
    observer.observe(viewport);
    observer.observe(content);
    if (content.parentElement) observer.observe(content.parentElement);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame.current);
      frame.current = 0;
    };
  }, [key, ready, positions, measure, queueMeasure]);

  useLayoutEffect(() => {
    const viewport = thread.current;
    if (!ready || !viewport) return;
    if (following.current) viewport.scrollTop = viewport.scrollHeight;
    queueMeasure();
  }, [ready, messages, streamedText, status, queueMeasure]);

  function scrollToTurn(id: string) {
    const viewport = thread.current;
    const turn = transcript.current?.querySelector<HTMLElement>('#' + CSS.escape('care-turn-' + id));
    if (!viewport || !turn) return;
    following.current = false;
    const inset = parseFloat(getComputedStyle(viewport).scrollPaddingTop) || 0;
    viewport.scrollTo({ top: turn.offsetTop - inset, behavior: scrollBehavior() });
    queueMeasure();
  }

  function scrollToLatest(keepFocus = false) {
    const viewport = thread.current;
    if (!viewport) return;
    following.current = true;
    if (keepFocus) viewport.focus({ preventScroll: true });
    viewport.scrollTo({ top: viewport.scrollHeight, behavior: keepFocus ? scrollBehavior() : 'instant' });
    queueMeasure();
  }

  return { thread, transcript, rail, trackScroll, scrollToTurn, scrollToLatest };
}

function scrollBehavior(): ScrollBehavior {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches ||
    document.documentElement.dataset.inputMode === 'keyboard' ? 'instant' : 'smooth';
}
