import type { GroupRow, Summary } from "@/types";
import { fmtHolding, fmtNum, fmtPnl, fmtR, pnlClass } from "@/lib/format";
import { Unit } from "@/components/ui";

type Row = { key: string } & Summary;

/** 그룹별 성과 표. 열이 많아서 좁은 화면에서는 가로 스크롤. */
export function StatTable({ rows, keyLabel = "구분" }: { rows: Row[] | GroupRow[]; keyLabel?: string }) {
  if (!rows.length) return <div className="py-4 text-sm text-muted">데이터 없음</div>;
  return (
    <div className="-mx-1 overflow-x-auto">
      <table className="num w-full min-w-[640px] text-sm">
        <thead>
          <tr className="border-b border-line text-left text-xs text-muted">
            <th className="whitespace-nowrap px-2 py-2 font-medium">{keyLabel}</th>
            <th className="whitespace-nowrap px-2 py-2 text-right font-medium">매매</th>
            <th className="whitespace-nowrap px-2 py-2 text-right font-medium">승률</th>
            <th className="whitespace-nowrap px-2 py-2 text-right font-medium">손익비</th>
            <th className="whitespace-nowrap px-2 py-2 text-right font-medium">평균이익<Unit /></th>
            <th className="whitespace-nowrap px-2 py-2 text-right font-medium">평균손실<Unit /></th>
            <th className="whitespace-nowrap px-2 py-2 text-right font-medium">총손익<Unit /></th>
            <th className="whitespace-nowrap px-2 py-2 text-right font-medium">평균R</th>
            <th className="whitespace-nowrap px-2 py-2 text-right font-medium">보유(중앙)</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.key} className="border-b border-line/60 last:border-0">
              <td className="whitespace-nowrap px-2 py-2 font-medium">{r.key}</td>
              <td className="whitespace-nowrap px-2 py-2 text-right">{r.trades}</td>
              <td className="whitespace-nowrap px-2 py-2 text-right">{r.trades ? `${fmtNum(r.win_rate, 1)}%` : "–"}</td>
              <td className="whitespace-nowrap px-2 py-2 text-right">{fmtNum(r.payoff_ratio)}</td>
              <td className="whitespace-nowrap px-2 py-2 text-right text-up">{r.trades ? fmtPnl(r.avg_win) : "–"}</td>
              <td className="whitespace-nowrap px-2 py-2 text-right text-down">{r.trades ? fmtPnl(r.avg_loss) : "–"}</td>
              <td className={`whitespace-nowrap px-2 py-2 text-right font-medium ${pnlClass(r.total_pnl)}`}>{fmtPnl(r.total_pnl)}</td>
              <td className={`whitespace-nowrap px-2 py-2 text-right ${pnlClass(r.avg_r)}`}>
                {fmtR(r.avg_r)}{r.r_trades ? <span className="ml-1 text-xs text-muted">({r.r_trades})</span> : null}
              </td>
              <td className="whitespace-nowrap px-2 py-2 text-right text-muted">{fmtHolding(r.avg_holding_min)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
