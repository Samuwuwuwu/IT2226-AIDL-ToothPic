import { createElement } from 'react';
import { IconChevronDown } from '@tabler/icons-react';
import {
  ActionIcon, Button, CloseButton, createTheme, Drawer, Input, Menu, Modal, SegmentedControl, Select,
} from '@mantine/core';
import { dialogTransition, menuTransition, sheetTransition } from '../styles/motion';
import styles from './Theme.module.css';

const dropdown = { dropdown: styles.dropdown, option: styles.option };
const overlayProps = { color: 'var(--ink)', backgroundOpacity: 0.24, blur: 5 };
const overlayClasses = {
  content: styles.overlayContent,
  header: styles.overlayHeader,
  title: styles.overlayTitle,
  close: styles.close,
};

export const theme = createTheme({
  fontFamily: 'var(--font-sans)',
  respectReducedMotion: true,
  fontSizes: { sm: '.875rem', md: '1rem' },
  headings: { fontFamily: 'var(--font-sans)', fontWeight: 'var(--weight-bold)' },
  colors: {
    lake: ['#eaf8f8', '#d8f0f2', '#b4e1e4', '#8acdd2', '#61b8bf',
      '#3eabb3', '#238b97', '#15717d', '#106873', '#115762'],
  },
  primaryColor: 'lake',
  primaryShade: 7,
  defaultRadius: 'lg',
  radius: { xs: '6px', sm: '10px', md: 'var(--radius-control)', lg: 'var(--radius-panel)', xl: '28px' },
  components: {
    Button: Button.extend({
      defaultProps: { size: 'md', radius: 'xl' },
      classNames: { root: styles.button, inner: styles.buttonInner, label: styles.buttonLabel + ' control-text',
        section: styles.buttonSection },
    }),
    ActionIcon: ActionIcon.extend({
      defaultProps: { size: 'var(--touch-size)', radius: 'xl', variant: 'default' },
      classNames: { root: styles.action, icon: styles.actionIcon },
    }),
    CloseButton: CloseButton.extend({ defaultProps: { radius: 'xl', iconSize: 19 }, classNames: { root: styles.close } }),
    Input: Input.extend({ classNames: { input: styles.field, section: styles.inputSection } }),
    InputWrapper: Input.Wrapper.extend({ classNames: { label: styles.label } }),
    Select: Select.extend({
      defaultProps: {
        allowDeselect: false,
        checkIconPosition: 'right',
        withAlignedLabels: true,
        scrollAreaProps: { offsetScrollbars: false },
        rightSection: createElement(IconChevronDown, { size: 17, stroke: 1.8, 'aria-hidden': true }),
        comboboxProps: { offset: 6, transitionProps: { ...menuTransition, exitDuration: 0 } },
      },
      classNames: dropdown,
    }),
    SegmentedControl: SegmentedControl.extend({
      classNames: { root: styles.segmented, label: styles.segmentLabel, control: styles.segmentControl,
        indicator: styles.segmentIndicator },
      defaultProps: { fullWidth: true, withItemsBorders: false, transitionDuration: 150 },
    }),
    Menu: Menu.extend({
      defaultProps: { offset: 8, transitionProps: menuTransition },
      classNames: { dropdown: styles.dropdown, item: styles.option, divider: styles.menuDivider },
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
