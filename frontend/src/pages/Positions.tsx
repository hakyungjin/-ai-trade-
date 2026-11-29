import { useEffect, useState } from "react";
import { AlertTriangle, RefreshCw } from "lucide-react";
import { api } from "../api";
import { baseSymbol, fmtHolding, fmtNum, fmtPct, fmtPnl, fmtPrice, pnlClass, QUOTE } from "../format";
import { useAsync } from "../hooks";
import type { Position } from "../types";
import { SideBadge } from "../components/ReviewPanel";
import { Button, Card, Empty, ErrorBox, Kpi, Segmented, Unit } from "../components/ui";

const REFRESH_SEC = 10;
const LIQ_WARN_PCT = 10; // 청산가까지 이 % 이내면 경고

export function PositionsPage() {
  const [demo, setDemo] = useState(false);
  const [auto, setAuto] = useState<"on" | "off">("on");
  const { data, error, loading, reload } = useAsync(() => api.positions(demo), [demo]);
  const events = useAsync(() => api.events(), []);
  const noKey = !!error?.includes("OKX_API_KEY");

  useEffect(() => {  // 10초마다 자동 갱신 (탭이 보일 때만, 키 없으면 멈춤)
    if (auto !== "on" || noKey) return;
    const id = setInterval(() => { if (!document.hidden) reload(); }, REFRESH_SEC * 1000);
    return () => clearInterval(id);
  }, [auto, reload, noKey]);

  const upcoming = events.data?.upcoming ?? [];

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-2">
        <Segmented size="sm" value={auto} onChange={setAuto}
          options={[{ value: "on", label: `자동 갱신 ${REFRESH_SEC}초` }, { value: "off", label: "수동" }]} />
        <Button onClick={reload} loading={loading}><RefreshCw className="size-4" /> 새로고침</Button>
        {data && <span className="text-xs text-muted">마지막 갱신 {data.fetched_at.slice(11)}</span>}
        <label className="ml-auto flex items-center gap-2 text-xs text-muted">
          <input type="checkbox" checked={demo} onChange={(e) => setDemo(e.target.checked)} className="accent-[var(--accent)]" />
          샘플 데이터로 보기
        </label>
      </div>

      {data?.demo && <div className="rounded-lg bg-accent/10 px-3 py-2 text-sm text-accent">샘플 데이터입니다. 실제 포지션이 아닙니다.</div>}
      {error && (
        <ErrorBox>
          {noKey ? <>OKX 키가 없어서 포지션을 못 가져왔어요. <code>.env</code>에 읽기 전용 키를 넣거나, 오른쪽 위 <b>샘플 데이터로 보기</b>를 켜보세요.</> : error}
        </ErrorBox>
      )}

      {upcoming.length > 0 && (data?.positions.length ?? 0) > 0 && (
        <div className="rounded-xl bg-warn-bg px-4 py-3 text-sm text-warn">
          <b>⏰ 포지션 보유 중 · 7일 내 이벤트</b>
          <span className="ml-2">{upcoming.map((e) => `${e.event_date.slice(5)} ${e.name}(${e.importance})`).join(" · ")}</span>
        </div>
      )}

      {data && (
        <>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <Kpi label="총 자산" value={fmtNum(data.account.total_equity, 2)} unit={QUOTE}
              hint="OKX 계정 전체 평가액 (USD 환산 ≈ USDT)" />
            <Kpi label="미실현 손익 (선물)" value={fmtPnl(data.account.upl_total)} unit={QUOTE}
              valueClass={pnlClass(data.account.upl_total)} />
            <Kpi label="USDT 잔고 / 사용 가능" value={`${fmtNum(data.account.usdt_equity, 2)}`} unit={`/ ${fmtNum(data.account.usdt_available, 2)}`} />
            <Kpi label="열린 포지션" value={`${data.positions.length}개`} />
          </div>

          <Card title={<>선물 포지션 <span className="ml-1 text-xs font-normal text-muted">가격·손익 단위 {QUOTE}</span></>}>
            {data.positions.length ? <PositionTable rows={data.positions} /> : <Empty>열린 선물 포지션이 없습니다.</Empty>}
            {data.skipped_non_usdt.length > 0 && (
              <p className="mt-2 text-xs text-muted">USDT 외 포지션 {data.skipped_non_usdt.length}개 제외: {data.skipped_non_usdt.join(", ")}</p>
            )}
          </Card>

          <Card title="현물 보유">
            {data.spot.length ? (
              <div className="-mx-1 overflow-x-auto">
                <table className="num w-full min-w-[560px] text-sm">
                  <thead>
                    <tr className="border-b border-line text-left text-xs text-muted">
                      <th className="px-2 py-2 font-medium">코인</th>
                      <th className="px-2 py-2 text-right font-medium">수량</th>
                      <th className="px-2 py-2 text-right font-medium">평가액<Unit /></th>
                      <th className="px-2 py-2 text-right font-medium">평단<Unit /></th>
                      <th className="px-2 py-2 text-right font-medium">미실현 손익<Unit /></th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.spot.map((s) => (
                      <tr key={s.coin} className="border-b border-line/60 last:border-0">
                        <td className="px-2 py-2 font-medium">{s.coin}</td>
                        <td className="px-2 py-2 text-right">{fmtNum(s.amount, 6)}</td>
                        <td className="px-2 py-2 text-right">{fmtNum(s.value, 2)}</td>
                        <td className="px-2 py-2 text-right text-muted">{fmtPrice(s.avg_price)}</td>
                        <td className={`px-2 py-2 text-right font-medium ${pnlClass(s.upl)}`}>
                          {fmtPnl(s.upl)}{s.upl_pct != null && <span className="ml-1 text-xs">({fmtPct(s.upl_pct)})</span>}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : <Empty>현물 보유 코인이 없습니다 (USDT·소액 제외).</Empty>}
          </Card>
        </>
      )}
    </div>
  );
}

function PositionTable({ rows }: { rows: Position[] }) {
  return (
    <div className="-mx-4 overflow-x-auto sm:-mx-5">
      <table className="num w-full min-w-[980px] text-sm">
        <thead>
          <tr className="border-b border-line text-left text-xs text-muted">
            <th className="px-2 py-2 pl-4 font-medium sm:pl-5">종목</th>
            <th className="px-2 py-2 font-medium">방향</th>
            <th className="px-2 py-2 text-right font-medium">규모<Unit /></th>
            <th className="px-2 py-2 text-right font-medium">진입가<Unit /></th>
            <th className="px-2 py-2 text-right font-medium">현재가<Unit /></th>
            <th className="px-2 py-2 text-right font-medium">미실현 손익<Unit /></th>
            <th className="px-2 py-2 text-right font-medium">ROE</th>
            <th className="px-2 py-2 text-right font-medium">청산가<Unit /></th>
            <th className="px-2 py-2 text-right font-medium">청산까지</th>
            <th className="px-2 py-2 pr-4 text-right font-medium sm:pr-5">보유</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((p) => {
            const danger = p.liq_distance_pct != null && p.liq_distance_pct < LIQ_WARN_PCT;
            return (
              <tr key={`${p.symbol}-${p.side}`} className="border-b border-line/60 last:border-0">
                <td className="whitespace-nowrap px-2 py-2.5 pl-4 sm:pl-5">
                  <span className="font-semibold">{baseSymbol(p.symbol)}</span>
                  <span className="ml-1.5 text-xs text-muted">{p.leverage ? `${fmtNum(p.leverage, 0)}x` : ""} {p.margin_mode === "isolated" ? "격리" : "교차"}</span>
                </td>
                <td className="px-2 py-2.5"><SideBadge side={p.side} /></td>
                <td className="px-2 py-2.5 text-right">{fmtNum(p.notional, 2)}<div className="text-xs text-muted">{fmtNum(p.contracts, 4)}계약</div></td>
                <td className="px-2 py-2.5 text-right">{fmtPrice(p.entry_price)}</td>
                <td className="px-2 py-2.5 text-right font-medium">{fmtPrice(p.mark_price)}</td>
                <td className={`px-2 py-2.5 text-right text-base font-semibold ${pnlClass(p.upl)}`}>{fmtPnl(p.upl)}</td>
                <td className={`px-2 py-2.5 text-right ${pnlClass(p.roe_pct)}`}>{fmtPct(p.roe_pct)}</td>
                <td className="px-2 py-2.5 text-right text-muted">{fmtPrice(p.liq_price)}</td>
                <td className={`whitespace-nowrap px-2 py-2.5 text-right ${danger ? "font-semibold text-crit" : "text-muted"}`}>
                  {danger && <AlertTriangle className="mr-1 inline size-3.5" />}
                  {p.liq_distance_pct != null ? `${fmtNum(p.liq_distance_pct, 1)}%` : "–"}
                </td>
                <td className="whitespace-nowrap px-2 py-2.5 pr-4 text-right text-muted sm:pr-5" title={`${p.opened_at} 진입`}>{fmtHolding(p.holding_min)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
