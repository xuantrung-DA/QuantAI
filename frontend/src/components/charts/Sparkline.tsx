interface SparklineProps {
  values: number[];
  width?: number;
  height?: number;
  tone?: "blue" | "gold";
  label?: string;
  fill?: boolean;
}

function points(values: number[], width: number, height: number): string {
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = max - min || 1;
  return values.map((value, index) => {
    const x = (index / Math.max(values.length - 1, 1)) * width;
    const y = height - ((value - min) / range) * (height - 8) - 4;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
}

export function Sparkline({ values, width = 240, height = 72, tone = "blue", label = "trend", fill = false }: SparklineProps) {
  const id = `spark-${tone}-${values.length}`;
  const line = points(values, width, height);
  return (
    <svg className={`sparkline sparkline-${tone}`} viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label} preserveAspectRatio="none">
      <defs>
        <linearGradient id={id} x1="0" x2="1">
          {tone === "gold" ? <><stop stopColor="#F2A93C"/><stop offset="1" stopColor="#FFD98E"/></> : <><stop stopColor="#4E9EF0"/><stop offset=".55" stopColor="#8B7FE8"/><stop offset="1" stopColor="#B39DFF"/></>}
        </linearGradient>
        <linearGradient id={`${id}-fill`} x1="0" y1="0" x2="0" y2="1">
          <stop stopColor={tone === "gold" ? "#F2A93C" : "#4E9EF0"} stopOpacity=".23" />
          <stop offset="1" stopColor={tone === "gold" ? "#F2A93C" : "#8B7FE8"} stopOpacity="0" />
        </linearGradient>
      </defs>
      {fill && <polygon points={`0,${height} ${line} ${width},${height}`} fill={`url(#${id}-fill)`} />}
      <polyline points={line} fill="none" stroke={`url(#${id})`} strokeWidth="2" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}
