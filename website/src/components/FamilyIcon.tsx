// Small "logo" per method family, used like the provider logos on Artificial Analysis.
// Drawn as SVG so it also works inside chart SVGs (pass x/y).

export function FamilyGlyph({ family, size = 16, x = 0, y = 0 }: { family: string; size?: number; x?: number; y?: number }) {
  const s = size / 16;
  const t = `translate(${x} ${y}) scale(${s})`;
  if (family === "q_learning") {
    // a Q-table: 3 × 3 grid with one highlighted cell
    return (
      <g transform={t}>
        <rect x={1} y={1} width={14} height={14} rx={3} fill="var(--fam-q)" />
        <path d="M5.7 1v14M10.3 1v14M1 5.7h14M1 10.3h14" stroke="#fff" strokeWidth={1.1} opacity={0.75} />
        <rect x={10.3} y={5.7} width={4.7} height={4.6} fill="#fff" opacity={0.9} />
      </g>
    );
  }
  if (family === "dqn") {
    // a tiny neural network
    return (
      <g transform={t}>
        <rect x={1} y={1} width={14} height={14} rx={3} fill="var(--fam-dqn)" />
        <path d="M4.5 5L8 4M4.5 5L8 8M4.5 11L8 8M4.5 11L8 12M8 4L11.5 8M8 8L11.5 8M8 12L11.5 8" stroke="#fff" strokeWidth={0.9} opacity={0.8} />
        {[[4.5, 5], [4.5, 11], [8, 4], [8, 8], [8, 12], [11.5, 8]].map(([cx, cy]) => (
          <circle key={`${cx}-${cy}`} cx={cx} cy={cy} r={1.5} fill="#fff" />
        ))}
      </g>
    );
  }
  // reference agents: a landing-pad flag
  return (
    <g transform={t}>
      <rect x={1} y={1} width={14} height={14} rx={3} fill="var(--fam-ref)" />
      <path d="M5 13V3.5" stroke="#fff" strokeWidth={1.4} strokeLinecap="round" />
      <path d="M5.6 3.6h5.6l-1.6 2.1 1.6 2.1H5.6z" fill="#fff" />
    </g>
  );
}

export function FamilyIcon({ family, size = 16 }: { family: string; size?: number }) {
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} style={{ display: "inline-block", verticalAlign: "-3px" }} aria-hidden>
      <FamilyGlyph family={family} size={size} />
    </svg>
  );
}
