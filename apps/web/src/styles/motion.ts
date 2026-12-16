import type { TransitionOverride } from '@mantine/core';

export const objectTransition = { type: 'spring', stiffness: 480, damping: 44 } as const;

const timingFunction = 'var(--ease-out)';
export const menuTransition: TransitionOverride = { transition: 'fade', duration: 125, exitDuration: 75, timingFunction };
export const dialogTransition: TransitionOverride = { transition: 'pop', duration: 185, exitDuration: 120, timingFunction };
export const sheetTransition: TransitionOverride = { transition: 'slide-up', duration: 245, exitDuration: 165, timingFunction };
