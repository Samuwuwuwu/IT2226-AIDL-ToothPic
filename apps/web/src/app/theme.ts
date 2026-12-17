import { createElement } from 'react';
import { IconChevronDown } from '@tabler/icons-react';
import {
  ActionIcon, Button, CloseButton, createTheme, Drawer, Input, Menu, Modal, Popover, SegmentedControl, Select, UnstyledButton,
} from '@mantine/core';
import { dialogTransition, popupTransition, segmentTransition, sheetTransition } from '../styles/motion';
import popupStyles from '../styles/popup-motion.module.css';
import styles from './Theme.module.css';

const popup = styles.dropdown + ' ' + popupStyles.popupMotion;
const dropdown = { dropdown: popup, option: styles.option };
const overlayProps = { color: 'var(--ink)', backgroundOpacity: 0.24, blur: 5 };
const overlayClasses = {
  content: styles.overlayContent,
  header: styles.overlayHeader,
  title: styles.overlayTitle,
  close: styles.close,
};

const actionVariants: Record<string, string> = {
  filled: styles.filled,
  hero: styles.hero,
  default: styles.raised,
  light: styles.light,
  subtle: styles.subtle,
  danger: styles.danger,
};

function actionVariant(variant: string | undefined, fallback: string) {
  return actionVariants[variant ?? fallback] ?? '';
}

export const theme = createTheme({
  fontFamily: 'var(--font-sans)',
  respectReducedMotion: true,
  fontSizes: { sm: '.875rem', md: '1rem' },
  spacing: { xs: '.5rem', sm: '.75rem', md: '1rem', lg: '1.5rem', xl: '2.5rem' },
  headings: { fontFamily: 'var(--font-sans)', fontWeight: 'var(--weight-bold)' },
  colors: {
    lake: ['#eaf8f8', '#d8f0f2', '#b4e1e4', '#8acdd2', '#61b8bf',
      '#3eabb3', '#238b97', '#15717d', '#106873', '#115762'],
  },
  primaryColor: 'lake',
  primaryShade: 7,
  defaultRadius: 'lg',
  radius: { xs: '.375rem', sm: '.625rem', md: '.875rem', lg: '1.125rem', xl: '1.75rem' },
  components: {
    Button: Button.extend({
      defaultProps: { size: 'md', radius: 'var(--radius-pill)', variant: 'filled' },
      classNames: (_, props) => ({ root: [styles.button, props.size === 'compact-sm' && styles.compactButton,
          actionVariant(props.variant, 'filled')].filter(Boolean).join(' '),
        inner: styles.buttonInner, label: styles.buttonLabel, section: styles.buttonSection }),
    }),
    UnstyledButton: UnstyledButton.extend({
      classNames: (_, props) => props.variant === 'raised' ? { root: styles.raised } : {},
    }),
    ActionIcon: ActionIcon.extend({
      defaultProps: { size: 'var(--touch-size)', radius: 'var(--radius-pill)', variant: 'default' },
      classNames: (_, props) => ({ root: [styles.action, actionVariant(props.variant, 'default')].join(' '),
        icon: styles.actionIcon }),
    }),
    CloseButton: CloseButton.extend({ defaultProps: { radius: 'var(--radius-pill)', iconSize: 19 },
      classNames: { root: styles.close + ' ' + styles.subtle } }),
    Input: Input.extend({ classNames: { input: styles.field, section: styles.inputSection } }),
    InputWrapper: Input.Wrapper.extend({ classNames: { label: styles.label } }),
    Select: Select.extend({
      defaultProps: {
        allowDeselect: false,
        checkIconPosition: 'right',
        withAlignedLabels: true,
        scrollAreaProps: { offsetScrollbars: false },
        rightSection: createElement(IconChevronDown, { size: 17, stroke: 1.8, 'aria-hidden': true }),
        comboboxProps: { offset: 6, transitionProps: popupTransition },
      },
      classNames: dropdown,
    }),
    SegmentedControl: SegmentedControl.extend({
      classNames: { root: styles.segmented, label: styles.segmentLabel, control: styles.segmentControl,
        indicator: styles.segmentIndicator },
      defaultProps: { fullWidth: true, withItemsBorders: false, ...segmentTransition },
    }),
    Menu: Menu.extend({
      defaultProps: { offset: 8, transitionProps: popupTransition },
      classNames: { dropdown: popup, item: styles.option, divider: styles.menuDivider },
    }),
    Popover: Popover.extend({
      defaultProps: { transitionProps: popupTransition },
      classNames: { dropdown: popup },
    }),
    Modal: Modal.extend({
      defaultProps: { centered: true, radius: 'xl', size: '27rem', padding: 'var(--overlay-padding)', overlayProps,
        transitionProps: dialogTransition },
      classNames: overlayClasses,
    }),
    Drawer: Drawer.extend({
      defaultProps: { radius: 'xl', padding: 'var(--overlay-padding)', overlayProps, transitionProps: sheetTransition },
      classNames: { ...overlayClasses, content: styles.sheetContent, body: styles.sheetBody },
    }),
  },
});
