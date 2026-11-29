import { useState } from "react";
import Markdown from "react-markdown";
import { Sparkles } from "lucide-react";
import { api } from "@/api/client";
import { baseSymbol, fmtHolding, fmtNum, fmtPnl, fmtR, pnlClass, QUOTE } from "@/lib/format";
import { useAction, useAsync } from "@/lib/hooks";
import type { Market, Period } from "@/types";
import { CumulativeChart } from "@/components/charts";
import { StatTable } from "@/features/analytics/StatTable";
import { Button, Card, Empty, ErrorBox, Kpi } from "@/components/ui";

export function AnalyticsPage({ period, markets }: { period: Period; markets: Market[] }) {
  const [nextDay, setNextDay] = useState(true);
  const { busy, run } = useAction();
  const [aiError, setAiError] = useState<string | null>(null);
  const { data, error } = useAsync(() => api.stats(period, markets, nextDay), [period, markets.join(), nextDay]);
  const history = useAsync(() => api.aiHistory(), []);

  if (error) return <ErrorBox>API 연결 실패: {error}</ErrorBox>;
  if (!data) return null;
  const { stats, cumulative, memos } = data;
  const o = stats.overall;
  if (!o.trades) return <Empty>매매 내역이 없습니다.</Empty>;
  const ev = stats.event_vs_normal!;

  const analyze = () => run("ai", async () => {
    setAiError(null);
    try {
      await api.analyze(period, markets, nextDay);
      history.reload();
    } catch (e) {
      setAiError((e as Error).message);
    }
  });

  const latest = history.data?.[0];

  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
        <Kpi label="총 매매" value={`${o.trades}건`} />
        <Kpi label="승률" value={`${fmtNum(o.win_rate, 1)}%`} />
        <Kpi label="평균 손익비" value={fmtNum(o.payoff_ratio)} hint="평균 이익 ÷ 평균 손실" />
        <Kpi label="총 손익" value={fmtPnl(o.total_pnl)} unit={QUOTE} valueClass={pnlClass(o.total_pnl)} />
        <Kpi label="최대 낙폭" value={fmtPnl(o.max_drawdown)} unit={QUOTE} valueClass={pnlClass(o.max_drawdown)} />
        <Kpi label="최대 연속 손실" value={`${o.max_consecutive_losses ?? 0}회`} />
        <Kpi label="평균 R" value={fmtR(o.avg_r)} valueClass={pnlClass(o.avg_r)} hint={`손절가 입력한 ${o.r_trades}건 기준`} />
        <Kpi label="누적 R" value={fmtR(o.total_r)} valueClass={pnlClass(o.total_r)} />
        <Kpi label="손절 초과 (−1.2R↓)" value={`${o.stop_overrun_trades ?? 0}건`}
          valueClass={o.stop_overrun_trades ? "text-crit" : ""} hint="계획 손절보다 20% 넘게 더 잃은 매매" />
        <Kpi label="보유시간 중앙값" value={fmtHolding(o.avg_holding_min)} />
      </div>

      <Card title={`누적 손익 (${QUOTE})`}>
        <CumulativeChart data={cumulative} />
      </Card>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title="빅이벤트 vs 평상시" actions={
          <label className="flex items-center gap-2 text-xs text-muted">
            <input type="checkbox" checked={nextDay} onChange={(e) => setNextDay(e.target.checked)} className="accent-[var(--accent)]" />
            다음날까지 이벤트 구간 (미국 지표는 KST 밤~새벽)
          </label>}>
          <StatTable rows={[
            { key: `이벤트 구간`, ...ev.event_day },
            { key: "중요도 '상' 이벤트", ...ev.high_importance_event_day },
            { key: "평상시", ...ev.normal_day },
          ]} />
        </Card>
        <Card title="원칙 준수별"><StatTable rows={stats.by_rule ?? []} keyLabel="원칙" /></Card>
        <Card title="롱 vs 숏"><StatTable rows={(stats.by_side ?? []).map((r) => ({ ...r, key: r.key === "long" ? "롱" : "숏" }))} keyLabel="방향" /></Card>
        <Card title="보유시간별"><StatTable rows={stats.by_holding_time ?? []} keyLabel="보유" /></Card>
        <Card title="태그별"><StatTable rows={stats.by_tag ?? []} keyLabel="태그" /></Card>
        <Card title="종목별"><StatTable keyLabel="종목" rows={(stats.by_symbol ?? []).map((r) => ({
          ...r, key: `${baseSymbol(r.key)} ${r.key.endsWith("-SWAP") ? "선물" : "현물"}` }))} /></Card>
      </div>

      <Card
        title={<span className="flex items-center gap-2"><Sparkles className="size-4" />AI 해석</span>}
        actions={<Button variant="primary" loading={busy === "ai"} onClick={analyze}>AI 분석 실행</Button>}
      >
        {o.trades < 20 && <p className="mb-3 text-xs text-warn">⚠️ 매매 {o.trades}건: 표본이 적어서 AI 해석은 참고만 하세요.</p>}
        <details className="mb-3 text-sm">
          <summary className="cursor-pointer text-muted">AI에 보내는 데이터 보기 (통계 + 메모 {memos.length}개)</summary>
          <pre className="mt-2 max-h-72 overflow-auto rounded-lg bg-surface-2 p-3 text-xs">{JSON.stringify(stats, null, 2)}</pre>
          <ul className="mt-2 list-disc pl-5 text-xs text-muted">{memos.map((m) => <li key={m}>{m}</li>)}</ul>
        </details>
        {aiError && <div className="mb-3"><ErrorBox>{aiError}</ErrorBox></div>}
        {latest ? (
          <div>
            <div className="mb-2 text-xs text-muted">{latest.created_at} · {latest.period} · {latest.provider}</div>
            <div className="prose-ai text-sm leading-relaxed"><Markdown>{latest.result}</Markdown></div>
            {history.data!.length > 1 && (
              <details className="mt-4 text-sm">
                <summary className="cursor-pointer text-muted">이전 분석 {history.data!.length - 1}개</summary>
                {history.data!.slice(1).map((h) => (
                  <div key={h.id} className="mt-3 border-t border-line pt-3">
                    <div className="mb-1 text-xs text-muted">{h.created_at} · {h.period} · {h.provider}</div>
                    <div className="prose-ai text-sm"><Markdown>{h.result}</Markdown></div>
                  </div>
                ))}
              </details>
            )}
          </div>
        ) : <Empty>아직 분석 기록이 없습니다. [AI 분석 실행]을 눌러보세요.</Empty>}
      </Card>
    </div>
  );
}
