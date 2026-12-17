import type { TransitionOverride } from '@mantine/core';
import type { Variants } from 'motion/react';

export const objectTransition = { type: 'spring', stiffness: 480, damping: 44 } as const;

const timingFunction = 'var(--ease-out)';
export const segmentTransition = { transitionDuration: 150, transitionTimingFunction: timingFunction };
export const popupTransition: TransitionOverride = {
  transition: {
    common: { transformOrigin: 'var(--popup-origin, center top)' },
    in: { opacity: 1, transform: 'none' },
    out: { opacity: 0, transform: 'translate(var(--popup-x, 0px), var(--popup-y, -4px)) scale(var(--popup-scale, .98))' },
    transitionProperty: 'opacity, transform',
  },
  duration: 150,
  exitDuration: 100,
  timingFunction,
};
export const dialogTransition: TransitionOverride = { transition: 'pop', duration: 185, exitDuration: 120, timingFunction };
export const sheetTransition: TransitionOverride = { transition: 'slide-up', duration: 245, exitDuration: 165, timingFunction };

export type RouteMotion = 'fade' | 'forward' | 'back' | 'reduce' | 'instant';

const routeEase: [number, number, number, number] = [.16, 1, .3, 1];
const routeOffset = (mode: RouteMotion) => mode === 'forward' ? 6 : mode === 'back' ? -6 : 0;

export const routeVariants: Variants = {
  enter: (mode: RouteMotion) => ({ opacity: 0, x: routeOffset(mode) }),
  shown: (mode: RouteMotion) => ({
    opacity: 1, x: 0,
    transition: { duration: mode === 'instant' ? 0 : mode === 'reduce' ? .12 : .18, ease: routeEase },
  }),
  leave: (mode: RouteMotion) => ({
    opacity: 0, x: -routeOffset(mode),
    transition: { duration: mode === 'instant' ? 0 : .12, ease: routeEase },
  }),
};
