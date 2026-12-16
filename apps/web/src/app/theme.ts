import { ActionIcon, Button, createTheme, Modal } from '@mantine/core';

const font = '"Segoe UI Variable", "Segoe UI", system-ui, sans-serif';

export const theme = createTheme({
  fontFamily: font,
  headings: { fontFamily: font, fontWeight: '690' },
  colors: {
    lake: ['#eaf8f8', '#d8f0f2', '#b4e1e4', '#8acdd2', '#61b8bf',
      '#43aeb8', '#258894', '#15717d', '#105e69', '#104c55'],
  },
  primaryColor: 'lake',
  primaryShade: 7,
  defaultRadius: 'md',
  radius: { xs: '6px', sm: '8px', md: '12px', lg: '16px', xl: '24px' },
  components: {
    Button: Button.extend({ defaultProps: { size: 'md' } }),
    ActionIcon: ActionIcon.extend({ defaultProps: { size: 44, variant: 'subtle' } }),
    Modal: Modal.extend({ defaultProps: { centered: true, radius: 'lg' } }),
  },
});
