import {
  Bar, BarChart, CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { fmtPnl, fmtUsdt, pnlClass } from "@/lib/format";
import type { DailyPnl } from "@/types";

const AXIS = { stroke: "var(--axis)", tick: { fill: "var(--muted)", fontSize: 11 }, tickLine: false } as const;
const toTs = (s: string) => new Date(s.replace(" ", "T")).getTime();
const mmdd = (ts: number) => {
  const d = new Date(ts);
  return `${d.getMonth() + 1}/${d.getDate()}`;
};
const compact = (v: number) => (Math.abs(v) >= 1000 ? `${(v / 1000).toFixed(1)}k` : `${v}`);

function TooltipBox({ children }: { children: React.ReactNode }) {
  return (
    <div className="num rounded-lg border border-line bg-surface px-3 py-2 text-xs shadow-lg">{children}</div>
  );
}

// ---------- 누적 손익 (단일 시리즈 → 범례 없음, 제목이 이름) ----------
export function CumulativeChart({ data }: { data: { t: string; pnl: number; cum: number }[] }) {
  const rows = data.map((d) => ({ ...d, ts: toTs(d.t) }));
  const last = rows.length - 1;
  return (
    <div className="h-64 w-full">
      <ResponsiveContainer>
        <LineChart data={rows} margin={{ top: 16, right: 56, bottom: 0, left: 0 }}>
          <CartesianGrid stroke="var(--grid)" vertical={false} />
          <XAxis dataKey="ts" type="number" scale="time" domain={["dataMin", "dataMax"]} tickFormatter={mmdd}
            minTickGap={40} {...AXIS} />
          <YAxis width={48} tickFormatter={compact} axisLine={false} {...AXIS} />
          <ReferenceLine y={0} stroke="var(--axis)" />
          <Tooltip
            cursor={{ stroke: "var(--axis)" }}
            content={({ active, payload }) => {
              if (!active || !payload?.length) return null;
              const p = payload[0].payload as (typeof rows)[number];
              return (
                <TooltipBox>
                  <div className="text-muted">{p.t}</div>
                  <div>누적 <b className={pnlClass(p.cum)}>{fmtUsdt(p.cum)}</b></div>
                  <div className="text-muted">이번 매매 <span className={pnlClass(p.pnl)}>{fmtUsdt(p.pnl)}</span></div>
                </TooltipBox>
              );
            }}
          />
          <Line
            type="linear" dataKey="cum" stroke="var(--series-1)" strokeWidth={2} isAnimationActive={false}
            activeDot={{ r: 5, stroke: "var(--surface)", strokeWidth: 2, fill: "var(--series-1)" }}
            dot={(props: { cx?: number; cy?: number; index?: number }) => {
              const { cx, cy, index } = props;
              if (index !== last || cx == null || cy == null) return <g key={index} />;
              return (
                <g key={index}>
                  <circle cx={cx} cy={cy} r={4} fill="var(--series-1)" stroke="var(--surface)" strokeWidth={2} />
                  <text x={cx + 8} y={cy + 4} fontSize={12} fontWeight={600} fill="var(--text)">
                    {fmtPnl(rows[last].cum)}
                  </text>
                </g>
              );
            }}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

// ---------- 일별 손익 (평상시 vs 빅이벤트 날) ----------
type BarShapeProps = { x?: number; y?: number; width?: number; height?: number; value?: number | [number, number] };

/** 데이터 끝(양수=위, 음수=아래)만 4px 둥글게, 기준선 쪽은 각지게 */
function roundedBar(fill: string) {
  return function Shape(props: unknown) {
    const { x = 0, y = 0, width = 0, height = 0, value } = props as BarShapeProps;
    const v = Array.isArray(value) ? value[1] - value[0] : value ?? 0;
    if (!height || !v) return <g />;
    const top = Math.min(y, y + height);
    const h = Math.abs(height);
    const r = Math.min(4, width / 2, h);
    const up = v > 0;
    const d = up
      ? `M${x},${top + h} V${top + r} Q${x},${top} ${x + r},${top} H${x + width - r} Q${x + width},${top} ${x + width},${top + r} V${top + h} Z`
      : `M${x},${top} V${top + h - r} Q${x},${top + h} ${x + r},${top + h} H${x + width - r} Q${x + width},${top + h} ${x + width},${top + h - r} V${top} Z`;
    return <path d={d} style={{ fill }} />;
  };
}

export function DailyPnlChart({ data, eventNames }: { data: DailyPnl[]; eventNames: Record<string, string[]> }) {
  const rows = data.map((d) => ({ ...d, normal: d.is_event ? null : d.pnl, event: d.is_event ? d.pnl : null }));
  return (
    <div>
      <div className="mb-2 flex gap-4 text-xs text-muted">
        <span className="flex items-center gap-1.5"><i className="inline-block size-2.5 rounded-sm" style={{ background: "var(--series-1)" }} />평상시</span>
        <span className="flex items-center gap-1.5"><i className="inline-block size-2.5 rounded-sm" style={{ background: "var(--series-2)" }} />빅이벤트 날</span>
      </div>
      <div className="h-60 w-full">
        <ResponsiveContainer>
          <BarChart data={rows} margin={{ top: 8, right: 8, bottom: 0, left: 0 }} barCategoryGap="20%">
            <CartesianGrid stroke="var(--grid)" vertical={false} />
            <XAxis dataKey="date" tickFormatter={(s: string) => s.slice(5).replace("-", "/")} minTickGap={24} {...AXIS} />
            <YAxis width={48} tickFormatter={compact} axisLine={false} {...AXIS} />
            <ReferenceLine y={0} stroke="var(--axis)" />
            <Tooltip
              cursor={{ fill: "var(--surface-2)" }}
              content={({ active, payload }) => {
                if (!active || !payload?.length) return null;
                const p = payload[0].payload as (typeof rows)[number];
                return (
                  <TooltipBox>
                    <div className="text-muted">{p.date} · 매매 {p.count}건</div>
                    <div>손익 <b className={pnlClass(p.pnl)}>{fmtUsdt(p.pnl)}</b></div>
                    {(eventNames[p.date] ?? []).map((n) => <div key={n} className="mt-0.5">📌 {n}</div>)}
                  </TooltipBox>
                );
              }}
            />
            <Bar dataKey="normal" stackId="d" shape={roundedBar("var(--series-1)")} isAnimationActive={false} />
            <Bar dataKey="event" stackId="d" shape={roundedBar("var(--series-2)")} isAnimationActive={false} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
