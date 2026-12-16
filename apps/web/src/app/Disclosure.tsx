import type { ReactNode } from 'react';
import { IconChevronDown } from '@tabler/icons-react';

export function Disclosure({ label, children }: { label: string; children: ReactNode }) {
  return <details className="disclosure">
    <summary className="item-row disclosure-trigger">
      <span>{label}</span>
      <IconChevronDown aria-hidden size={18} stroke={1.7} />
    </summary>
    <div className="disclosure-content">{children}</div>
  </details>;
}
