import { useEffect, useState } from "react";
import { BarChart3, CalendarClock, NotebookPen, Wallet } from "lucide-react";
import type { Market, Period } from "@/types";
import { JournalPage } from "@/features/journal/JournalPage";
import { PositionsPage } from "@/features/positions/PositionsPage";
import { EventsPage } from "@/features/events/EventsPage";
import { AnalyticsPage } from "@/features/analytics/AnalyticsPage";
import { Segmented, ToastProvider } from "@/components/ui";

type Tab = "positions" | "journal" | "events" | "stats";
const TABS: { id: Tab; label: string; icon: typeof NotebookPen }[] = [
  { id: "positions", label: "현재 포지션", icon: Wallet },
  { id: "journal", label: "매매일지 · 복기", icon: NotebookPen },
  { id: "events", label: "빅이벤트", icon: CalendarClock },
  { id: "stats", label: "통계 · AI", icon: BarChart3 },
];

function load<T>(key: string, fallback: T): T {
  try {
    const v = localStorage.getItem(key);
    return v ? (JSON.parse(v) as T) : fallback;
  } catch {
    return fallback;
  }
}
function save(key: string, v: unknown) {
  try { localStorage.setItem(key, JSON.stringify(v)); } catch { /* 저장 불가 환경 */ }
}

export default function App() {
  const [tab, setTab] = useState<Tab>(() => {
    const h = location.hash.slice(1) as Tab;
    return TABS.some((t) => t.id === h) ? h : "journal";
  });
  const [period, setPeriod] = useState<Period>(() => load("period", "all"));
  const [markets, setMarkets] = useState<Market[]>(() => load("markets", ["swap", "spot"]));
  const [pnlStyle, setPnlStyle] = useState<"global" | "kr">(() => load("pnlStyle", "global"));

  useEffect(() => { if (location.hash.slice(1) !== tab) location.hash = tab; }, [tab]);
  useEffect(() => {  // 뒤로가기/주소 직접 입력 시 탭 동기화
    const onHash = () => {
      const h = location.hash.slice(1) as Tab;
      if (TABS.some((t) => t.id === h)) setTab(h);
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  useEffect(() => { save("period", period); }, [period]);
  useEffect(() => { save("markets", markets); }, [markets]);
  useEffect(() => {
    save("pnlStyle", pnlStyle);
    document.documentElement.dataset.pnl = pnlStyle;
  }, [pnlStyle]);

  const marketValue = markets.length === 2 ? "both" : markets[0];

  return (
    <ToastProvider>
      <header className="sticky top-0 z-30 border-b border-line bg-surface/90 backdrop-blur">
        <div className="mx-auto flex max-w-[1400px] flex-wrap items-center gap-x-6 gap-y-2 px-4 py-2.5 sm:px-6">
          <div className="text-[15px] font-bold">📒 매매일지</div>
          <nav className="flex gap-1">
            {TABS.map(({ id, label, icon: Icon }) => (
              <button key={id} onClick={() => setTab(id)}
                className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition ${
                  tab === id ? "bg-surface-2 text-ink" : "text-muted hover:text-ink"}`}>
                <Icon className="size-4" /><span className="hidden sm:inline">{label}</span>
              </button>
            ))}
          </nav>
          <div className="ml-auto flex flex-wrap items-center gap-2">
            {(tab === "journal" || tab === "stats") && <>
            <Segmented<Period> size="sm" value={period} onChange={setPeriod}
              options={[{ value: "7d", label: "7일" }, { value: "30d", label: "30일" }, { value: "90d", label: "90일" }, { value: "all", label: "전체" }]} />
            <Segmented<"both" | Market> size="sm" value={marketValue}
              onChange={(v) => setMarkets(v === "both" ? ["swap", "spot"] : [v])}
              options={[{ value: "both", label: "전체" }, { value: "swap", label: "선물" }, { value: "spot", label: "현물" }]} />
            </>}
            <button onClick={() => setPnlStyle((s) => (s === "kr" ? "global" : "kr"))}
              title="손익 색상: 수익=초록(글로벌) / 수익=빨강(국내)"
              className="rounded-lg border border-line px-2 py-1 text-xs text-muted hover:text-ink">
              수익 <span className="font-bold text-up">●</span> 손실 <span className="font-bold text-down">●</span>
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1400px] px-4 py-5 sm:px-6">
        {tab === "positions" && <PositionsPage />}
        {tab === "journal" && <JournalPage period={period} markets={markets} />}
        {tab === "events" && <EventsPage />}
        {tab === "stats" && <AnalyticsPage period={period} markets={markets} />}
      </main>
    </ToastProvider>
  );
}
