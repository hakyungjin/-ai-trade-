import { useEffect, useMemo, useState } from "react";
import { Download, FlaskConical, RefreshCw, Trash2 } from "lucide-react";
import { api } from "@/api/client";
import { baseSymbol, fmtHolding, fmtPct, fmtPnl, fmtPrice, fmtR, pnlClass, QUOTE } from "@/lib/format";
import { useAction, useAsync } from "@/lib/hooks";
import type { Market, Period, Trade } from "@/types";
import { ReviewPanel } from "@/features/journal/ReviewPanel";
import { Button, Card, Empty, ErrorBox, Kpi, Segmented, SideBadge, Tag, Unit, useToast } from "@/components/ui";

export function JournalPage({ period, markets }: { period: Period; markets: Market[] }) {
  const toast = useToast();
  const { busy, run } = useAction();
  const { data, error, loading, reload } = useAsync(() => api.trades(period, markets), [period, markets.join()]);
  const [onlyTodo, setOnlyTodo] = useState<"all" | "todo">("all");
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [importMarkets, setImportMarkets] = useState<Market[]>(["swap", "spot"]);

  const trades = useMemo(
    () => (data?.trades ?? []).filter((t) => onlyTodo === "all" || !t.reviewed_at),
    [data, onlyTodo],
  );
  const selected = data?.trades.find((t) => t.id === selectedId) ?? null;

  // 처음 열면 복기 안 한 첫 매매 선택
  useEffect(() => {
    if (selectedId == null && data?.trades.length) {
      setSelectedId((data.trades.find((t) => !t.reviewed_at) ?? data.trades[0]).id);
    }
  }, [data, selectedId]);

  const act = (key: string, fn: () => Promise<string>) =>
    run(key, async () => {
      try {
        toast("ok", await fn());
        reload();
      } catch (e) {
        toast("err", (e as Error).message);
      }
    });

  return (
    <div className="flex flex-col gap-4">
      <Card>
        <div className="flex flex-wrap items-center gap-2">
          <Segmented<"both" | Market>
            size="sm"
            value={importMarkets.length === 2 ? "both" : importMarkets[0]}
            onChange={(v) => setImportMarkets(v === "both" ? ["swap", "spot"] : [v])}
            options={[{ value: "both", label: "선물+현물" }, { value: "swap", label: "선물" }, { value: "spot", label: "현물" }]}
          />
          <Button variant="primary" loading={busy === "import"}
            onClick={() => act("import", async () => {
              const r = await api.importOkx(importMarkets);
              const skip = r.skipped_non_usdt.length ? ` · USDT 외 ${r.skipped_non_usdt.length}종 제외(${r.skipped_non_usdt.slice(0, 3).join(", ")})` : "";
              return `🔒 읽기 전용 키 확인 · 조회 ${r.fetched}건 / 신규 ${r.inserted}건${skip}`;
            })}>
            <RefreshCw className="size-4" /> OKX 거래내역 불러오기
          </Button>
          <div className="ml-auto flex flex-wrap gap-2">
            <Button loading={busy === "dummy"} onClick={() => act("dummy", async () => `더미 ${(await api.addDummy()).inserted}건 추가`)}>
              <FlaskConical className="size-4" /> 더미 추가
            </Button>
            <Button variant="danger" loading={busy === "undummy"}
              onClick={() => act("undummy", async () => `더미 ${(await api.deleteDummy()).deleted}건 삭제`)}>
              <Trash2 className="size-4" /> 더미 삭제
            </Button>
            <a href={api.csvUrl(period, markets)}
              className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-line bg-surface px-3 text-sm font-medium hover:bg-surface-2">
              <Download className="size-4" /> CSV
            </a>
          </div>
        </div>
      </Card>

      {error && <ErrorBox>API 연결 실패: {error} (backend에서 python -m app.main 실행 중인지 확인)</ErrorBox>}

      <div className="grid grid-cols-3 gap-3">
        <Kpi label="매매" value={`${data?.summary.count ?? 0}건`} />
        <Kpi label="복기 안 한 매매" value={`${data?.summary.unreviewed ?? 0}건`}
          valueClass={data?.summary.unreviewed ? "text-warn" : ""} />
        <Kpi label="기간 손익" value={fmtPnl(data?.summary.total_pnl ?? 0)} unit={QUOTE} valueClass={pnlClass(data?.summary.total_pnl)} />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1fr)_380px]">
        <Card
          title={<>매매 목록 <span className="ml-1 text-xs font-normal text-muted">가격·손익 단위 {QUOTE}</span></>}
          actions={<Segmented size="sm" value={onlyTodo} onChange={setOnlyTodo}
            options={[{ value: "all", label: "전체" }, { value: "todo", label: "복기 안 함" }]} />}
        >
          {!loading && !trades.length ? (
            <Empty>{onlyTodo === "todo" && data?.trades.length ? "모든 매매 복기 완료 👍" : "매매 내역이 없습니다. OKX에서 불러오거나 더미 데이터를 추가하세요."}</Empty>
          ) : (
            <TradeTable trades={trades} selectedId={selectedId} onSelect={setSelectedId} />
          )}
        </Card>

        <Card title="✍️ 복기" className="lg:sticky lg:top-20 lg:self-start">
          {selected ? (
            <ReviewPanel trade={selected} onSaved={reload} onClose={() => setSelectedId(null)} />
          ) : (
            <Empty>왼쪽 목록에서 매매를 선택하세요.</Empty>
          )}
        </Card>
      </div>
    </div>
  );
}

function TradeTable({ trades, selectedId, onSelect }: {
  trades: Trade[]; selectedId: number | null; onSelect: (id: number) => void;
}) {
  return (
    <div className="-mx-4 max-h-[640px] overflow-auto sm:-mx-5">
      <table className="num w-full min-w-[920px] text-sm">
        <thead className="sticky top-0 z-10 bg-surface">
          <tr className="border-b border-line text-left text-xs text-muted">
            {["날짜", "종목", "방향", "진입가", "청산가", "손익", "수익률", "ROE", "보유", "R", "태그", "원칙", "메모"].map((h, i) => (
              <th key={h} className={`whitespace-nowrap px-2 py-2 font-medium first:pl-4 sm:first:pl-5 ${i >= 3 && i <= 9 ? "text-right" : ""}`}>
                {h}{i >= 3 && i <= 5 && <Unit />}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {trades.map((t) => (
            <tr key={t.id} onClick={() => onSelect(t.id)}
              className={`cursor-pointer border-b border-line/60 transition ${
                t.id === selectedId ? "bg-accent/10" : "hover:bg-surface-2"}`}>
              <td className="whitespace-nowrap px-2 py-2 pl-4 text-muted sm:pl-5">
                {t.traded_at.slice(5)}{!t.reviewed_at && <span className="ml-1.5 inline-block size-1.5 rounded-full bg-warn align-middle" title="복기 안 함" />}
              </td>
              <td className="whitespace-nowrap px-2 py-2 font-medium" title={t.symbol}>{baseSymbol(t.symbol)}
                <span className="ml-1 text-xs text-muted">{t.market === "swap" ? "선물" : "현물"}</span></td>
              <td className="px-2 py-2"><SideBadge side={t.side} /></td>
              <td className="px-2 py-2 text-right">{fmtPrice(t.entry_price)}</td>
              <td className="px-2 py-2 text-right">{fmtPrice(t.exit_price)}</td>
              <td className={`px-2 py-2 text-right font-semibold ${pnlClass(t.pnl)}`}>{fmtPnl(t.pnl)}</td>
              <td className={`px-2 py-2 text-right ${pnlClass(t.pnl_pct)}`}>{fmtPct(t.pnl_pct)}</td>
              <td className={`px-2 py-2 text-right ${pnlClass(t.roe_pct)}`}>
                {t.leverage && t.leverage > 1 ? fmtPct(t.roe_pct) : <span className="text-muted">–</span>}</td>
              <td className="whitespace-nowrap px-2 py-2 text-right text-muted">{fmtHolding(t.holding_min)}</td>
              <td className={`px-2 py-2 text-right ${pnlClass(t.r_multiple)}`}>{fmtR(t.r_multiple)}</td>
              <td className="px-2 py-2"><div className="flex gap-1">{t.tags.split(/\s+/).filter(Boolean).map((x) => <Tag key={x}>{x}</Tag>)}</div></td>
              <td className={`px-2 py-2 text-center font-semibold ${t.rule_followed === "X" ? "text-crit" : "text-muted"}`}>{t.rule_followed || ""}</td>
              <td className="max-w-[200px] truncate px-2 py-2 pr-4 text-muted" title={t.memo}>{t.memo}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
