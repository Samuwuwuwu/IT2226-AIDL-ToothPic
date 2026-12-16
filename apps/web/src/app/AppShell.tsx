import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { ActionIcon } from '@mantine/core';
import { IconArrowLeft } from '@tabler/icons-react';
import { LayoutGroup } from 'motion/react';
import { Outlet, ScrollRestoration, useLocation, useMatches, useNavigate, useOutletContext } from 'react-router';
import { useWorkspace } from '../features/care/useWorkspace';
import { BottomNavigation } from './BottomNavigation';
import styles from './Shell.module.css';

type ReadingSize = 'standard' | 'large';
type ReadingPreferences = { readingSize: ReadingSize; setReadingSize: (value: ReadingSize) => void };
const readingSizeKey = 'toothpic-reading-size';

export function useReadingPreferences() {
  return useOutletContext<ReadingPreferences>();
}

export function AppShell() {
  const workspace = useWorkspace();
  const [readingSize, setReadingSize] = useState<ReadingSize>(() => {
    try { return localStorage.getItem(readingSizeKey) === 'large' ? 'large' : 'standard'; }
    catch { return 'standard'; }
  });
  const matches = useMatches();
  const route = matches.at(-1)?.id;
  const main = useRef<HTMLElement>(null);
  const previousRoute = useRef(route);
  const focused = matches.some(({ handle }) => (handle as { focused?: boolean } | undefined)?.focused);

  useLayoutEffect(() => {
    document.documentElement.dataset.readingSize = readingSize;
    return () => { delete document.documentElement.dataset.readingSize; };
  }, [readingSize]);

  useEffect(() => {
    try { localStorage.setItem(readingSizeKey, readingSize); } catch { /* Storage is optional. */ }
  }, [readingSize]);
  useEffect(() => {
    const root = document.documentElement;
    const usePointer = () => { root.dataset.inputMode = 'pointer'; };
    const useKeyboard = (event: KeyboardEvent) => {
      const target = event.target;
      const editing = target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement ||
        (target instanceof HTMLElement && target.isContentEditable);
      if (event.key === 'Tab' || (!editing && (event.key === 'Enter' || event.key === ' '))) {
        root.dataset.inputMode = 'keyboard';
      }
    };
    root.addEventListener('pointerdown', usePointer, true);
    root.addEventListener('keydown', useKeyboard, true);
    return () => {
      root.removeEventListener('pointerdown', usePointer, true);
      root.removeEventListener('keydown', useKeyboard, true);
      delete root.dataset.inputMode;
    };
  }, []);
  useEffect(() => {
    if (previousRoute.current !== route) main.current?.focus({ preventScroll: true });
    previousRoute.current = route;
  }, [route]);

  return <LayoutGroup>
    <a href="#content" className={styles.skip}>Skip to content</a>
    <div className={focused ? styles.focused : styles.shell}>
      <main ref={main} id="content" tabIndex={-1}>
        <Outlet context={{ ...workspace, readingSize, setReadingSize }} />
      </main>
    </div>
    {!focused && <BottomNavigation cameraState={fromApp} className={styles.navigation} />}
    <ScrollRestoration />
  </LayoutGroup>;
}

export function useBack(fallback: string) {
  const location = useLocation();
  const navigate = useNavigate();
  return () => location.state?.fromApp ? navigate(-1) : navigate(fallback, { replace: true });
}

export const fromApp = { fromApp: true };

export function ScreenHeader({ title, back, left, right }: {
  title: string; back?: string; left?: ReactNode; right?: ReactNode;
}) {
  const goBack = useBack(back ?? '/');
  return <header className={styles.header}>
    <div>{back ? <ActionIcon aria-label="Back" onClick={goBack}>
      <IconArrowLeft size={22} stroke={1.7} />
    </ActionIcon> : left}</div>
    <h1>{title}</h1>
    <div>{right}</div>
  </header>;
}
