export function IconMaterials() {
  return <svg width="0" height="0" aria-hidden="true" focusable="false" className="icon-materials">
    <defs>
      <linearGradient id="toothpic-icon-neutral" gradientUnits="userSpaceOnUse" x1="2" y1="2" x2="22" y2="22">
        <stop stopColor="var(--icon-neutral-light)" />
        <stop offset="1" stopColor="var(--icon-neutral-dark)" />
      </linearGradient>
      <linearGradient id="toothpic-icon-accent" gradientUnits="userSpaceOnUse" x1="2" y1="2" x2="22" y2="22">
        <stop stopColor="var(--icon-accent-light)" />
        <stop offset="1" stopColor="var(--icon-accent-dark)" />
      </linearGradient>
      <linearGradient id="toothpic-icon-report" gradientUnits="userSpaceOnUse" x1="2" y1="2" x2="22" y2="22">
        <stop stopColor="var(--report-icon-light)" />
        <stop offset="1" stopColor="var(--report-ink)" />
      </linearGradient>
      <linearGradient id="toothpic-icon-selected" gradientUnits="userSpaceOnUse" x1="2" y1="2" x2="22" y2="22">
        <stop stopColor="var(--icon-inset-dark)" />
        <stop offset="1" stopColor="var(--icon-inset-light)" />
      </linearGradient>
      <linearGradient id="toothpic-icon-empty" gradientUnits="userSpaceOnUse" x1="0" y1="5" x2="24" y2="19">
        <stop stopColor="var(--cyan-400)" />
        <stop offset="1" stopColor="var(--mint-400)" />
      </linearGradient>
      <filter id="toothpic-icon-inset" x="-30%" y="-30%" width="160%" height="160%" colorInterpolationFilters="sRGB">
        <feGaussianBlur in="SourceAlpha" stdDeviation=".65" result="soft" />
        <feOffset in="soft" dx=".4" dy="1" result="shifted" />
        <feComposite in="SourceAlpha" in2="shifted" operator="out" result="edge" />
        <feFlood floodColor="var(--icon-inset-shadow)" floodOpacity=".7" result="color" />
        <feComposite in="color" in2="edge" operator="in" result="shade" />
        <feComposite in="shade" in2="SourceGraphic" operator="over" />
      </filter>
      <filter id="toothpic-icon-relief" x="-35%" y="-35%" width="170%" height="170%" colorInterpolationFilters="sRGB">
        <feMorphology in="SourceAlpha" operator="dilate" radius=".65" result="rim" />
        <feGaussianBlur in="rim" stdDeviation=".8" result="soft" />
        <feOffset in="soft" dx=".8" dy="1.5" result="offset" />
        <feFlood floodColor="var(--icon-relief-shadow)" floodOpacity=".35" result="shadow-color" />
        <feComposite in="shadow-color" in2="offset" operator="in" result="shadow" />
        <feFlood floodColor="var(--icon-rim)" result="rim-color" />
        <feComposite in="rim-color" in2="rim" operator="in" result="edge" />
        <feMerge>
          <feMergeNode in="shadow" />
          <feMergeNode in="edge" />
          <feMergeNode in="SourceGraphic" />
        </feMerge>
      </filter>
      <filter id="toothpic-icon-empty-inset" x="-20%" y="-20%" width="140%" height="140%" colorInterpolationFilters="sRGB">
        <feGaussianBlur in="SourceAlpha" stdDeviation=".8" result="soft-color" />
        <feOffset in="soft-color" dx=".3" dy="1.2" result="offset-color" />
        <feComposite in="SourceAlpha" in2="offset-color" operator="out" result="inner-edge" />
        <feFlood floodColor="var(--empty-icon-inset)" floodOpacity=".48" result="inset-color" />
        <feComposite in="inset-color" in2="inner-edge" operator="in" result="inset" />
        <feComposite in="inset" in2="SourceGraphic" operator="over" />
      </filter>
    </defs>
  </svg>;
}
