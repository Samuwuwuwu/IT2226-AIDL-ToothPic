import { IconActivity, IconBrush, IconChevronRight, IconDental, IconFileDescription } from '@tabler/icons-react';
import { Link } from 'react-router';
import { fromApp, ScreenHeader } from '../../app/AppShell';
import { useCareWorkspace } from '../care/useWorkspace';

const tasks = [
  { label: 'Understand a dental concern', question: 'What can cause bleeding gums?', icon: IconActivity },
  { label: 'Learn about a treatment', question: 'What happens during a dental cleaning?', icon: IconDental },
  { label: 'Improve my oral care', question: 'How should I clean between my teeth?', icon: IconBrush },
];

export function Explore() {
  const { setDraft } = useCareWorkspace();
  return <section className="page reading-page">
    <ScreenHeader title="Explore" />
    <ul className="item-list">
      <li><Link className="item-row press" to="/records?kind=reports">
        <IconFileDescription size={22} stroke={1.65} aria-hidden />
        <span>Understand a report</span><IconChevronRight size={18} stroke={1.65} aria-hidden />
      </Link></li>
      {tasks.map(({ label, question, icon: Icon }) => <li key={label}>
        <Link className="item-row press" to="/care" state={fromApp} onClick={(event) => {
          if (event.button === 0 && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey) {
            setDraft('new', question);
          }
        }}>
          <Icon size={22} stroke={1.65} aria-hidden />
          <span>{label}</span><IconChevronRight size={18} stroke={1.65} aria-hidden />
        </Link>
      </li>)}
    </ul>
  </section>;
}
