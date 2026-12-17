import { Button } from '@mantine/core';
import type { ButtonProps } from '@mantine/core';
import type { MouseEventHandler, ReactNode } from 'react';
import { Link } from 'react-router';
import type { LinkProps } from 'react-router';

type HeroActionProps = Pick<ButtonProps, 'children' | 'leftSection' | 'rightSection'> & (
  | { to: LinkProps['to']; state?: LinkProps['state']; illustration: ReactNode; className?: string }
  | { to?: never; onClick: MouseEventHandler<HTMLButtonElement>; disabled?: boolean; loading?: boolean }
);

export function HeroAction(props: HeroActionProps) {
  const { children, leftSection, rightSection } = props;
  if (props.to !== undefined) {
    return <Button component="a" variant="hero" size="xl" mod="illustrated" className={props.className}
      leftSection={leftSection} rightSection={rightSection}
      renderRoot={({ children: face, ...root }) => <Link {...root} to={props.to} state={props.state}>
        {props.illustration}{face}
      </Link>}>{children}</Button>;
  }
  return <Button variant="hero" size="xl" leftSection={leftSection} rightSection={rightSection}
    onClick={props.onClick} disabled={props.disabled} loading={props.loading} aria-busy={props.loading}>
    {children}
  </Button>;
}
