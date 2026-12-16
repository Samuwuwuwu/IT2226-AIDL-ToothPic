import { forwardRef, useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { ActionIcon } from '@mantine/core';
import { IconArrowLeft } from '@tabler/icons-react';
import { AnimatePresence, LayoutGroup, motion, useIsPresent, useReducedMotion } from 'motion/react';
import { ScrollRestoration, useLocation, useMatches, useNavigate, useNavigationType, useOutlet, useOutletContext } from 'react-router';
import { useWorkspace } from '../features/care/useWorkspace';
import { routeVariants } from '../styles/motion';
import type { RouteMotion } from '../styles/motion';
import { BottomNavigation } from './BottomNavigation';
import { IconMaterials } from './IconMaterials';
import styles from './Shell.module.css';

type ReadingSize = 'standard' | 'large';
type ReadingPreferences = { readingSize: ReadingSize; setReadingSize: (value: ReadingSize) => void };
const readingSizeKey = 'toothpic-reading-size';

const RouteView = forwardRef<HTMLDivElement, { children: ReactNode; mode: RouteMotion }>(function RouteView({ children, mode }, ref) {
  const present = useIsPresent();
  return <motion.div ref={ref} className={styles.routeView} data-route-view
    inert={!present} aria-hidden={!present || undefined} custom={mode}
    variants={routeVariants} initial={mode === 'instant' ? false : 'enter'} animate="shown" exit="leave">
    {children}
  </motion.div>;
});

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
  const conversationViewport = matches.some(({ handle }) => (handle as { conversationViewport?: boolean } | undefined)?.conversationViewport);
  const frame = useRef<HTMLDivElement>(null);
  const main = useRef<HTMLElement>(null);
  const previousRoute = useRef(route);
  const focused = matches.some(({ handle }) => (handle as { focused?: boolean } | undefined)?.focused);
  const previousFocused = useRef(focused);
  const navigationType = useNavigationType();
  const reducedMotion = useReducedMotion();
  const previousMotion = useRef<RouteMotion>('fade');
  const mode: RouteMotion = previousRoute.current === route ? previousMotion.current
    : document.documentElement.dataset.inputMode === 'keyboard' ? 'instant'
    : reducedMotion ? 'reduce'
    : focused || previousFocused.current ? navigationType === 'POP' ? 'back' : 'forward'
    : 'fade';
  const outlet = useOutlet({ ...workspace, readingSize, setReadingSize });

  useLayoutEffect(() => {
    const element = frame.current;
    const viewport = window.visualViewport;
    if (!conversationViewport || !element || !viewport) return;
    function updateViewport() {
      if (!element || !viewport) return;
      if (viewport.scale !== 1) {
        element.style.removeProperty('--visual-viewport-height');
        element.removeAttribute('data-keyboard-open');
        return;
      }
      element.style.setProperty('--visual-viewport-height', viewport.height + 'px');
      element.toggleAttribute('data-keyboard-open', document.documentElement.clientHeight - viewport.height > 120);
    }
    updateViewport();
    viewport.addEventListener('resize', updateViewport);
    window.addEventListener('resize', updateViewport);
    return () => {
      viewport.removeEventListener('resize', updateViewport);
      window.removeEventListener('resize', updateViewport);
      element.style.removeProperty('--visual-viewport-height');
      element.removeAttribute('data-keyboard-open');
    };
  }, [conversationViewport]);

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
      const editing = (target instanceof HTMLInputElement && !target.readOnly &&
        !['radio', 'checkbox', 'button', 'submit', 'reset', 'range', 'color', 'file'].includes(target.type)) ||
        target instanceof HTMLTextAreaElement ||
        (target instanceof HTMLElement && target.isContentEditable);
      if (event.key === 'Tab' || (!editing && (event.key === 'Enter' || event.key === ' ' ||
        event.key === 'Escape' || event.key.startsWith('Arrow')))) {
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
  useLayoutEffect(() => {
    if (previousRoute.current !== route) main.current?.focus({ preventScroll: true });
    previousRoute.current = route;
    previousFocused.current = focused;
    previousMotion.current = mode;
  }, [route, focused, mode]);

  return <LayoutGroup>
    <IconMaterials />
    <a href="#content" className={styles.skip}>Skip to content</a>
    <div className={styles.frame} ref={frame}>
      <div className={focused ? styles.focused : styles.shell}>
        <main ref={main} id="content" tabIndex={-1}>
          <AnimatePresence initial={false} mode="popLayout" custom={mode}>
            <RouteView key={route} mode={mode}>{outlet}</RouteView>
          </AnimatePresence>
        </main>
      </div>
      {!focused && <BottomNavigation cameraState={fromApp} className={styles.navigation} />}
    </div>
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
