import type {
  Analysis, DailyPnl, EventRow, Importance, Market, NewsItem, Period, PositionsResponse, StatsResponse, TradesResponse,
} from "@/types";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") msg = body.detail;
      else if (Array.isArray(body.detail)) msg = body.detail.map((d: { msg: string }) => d.msg).join(", ");
    } catch {
      /* JSON 아님 */
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

const json = (body: unknown): RequestInit => ({ body: JSON.stringify(body) });
export const filterQuery = (period: Period, markets: Market[]) =>
  `period=${period}&markets=${markets.join(",")}`;

export const api = {
  trades: (period: Period, markets: Market[]) =>
    req<TradesResponse>(`/api/trades?${filterQuery(period, markets)}`),
  csvUrl: (period: Period, markets: Market[]) => `/api/trades/export?${filterQuery(period, markets)}`,
  importOkx: (markets: Market[]) =>
    req<{ fetched: number; inserted: number; skipped_non_usdt: string[] }>("/api/trades/import", { method: "POST", ...json({ markets }) }),
  addDummy: () => req<{ inserted: number }>("/api/trades/dummy?n=30", { method: "POST" }),
  deleteDummy: () => req<{ deleted: number }>("/api/trades/dummy", { method: "DELETE" }),
  saveReview: (id: number, body: { tags: string[]; rule_followed: string; memo: string; stop_price: number | null }) =>
    req<{ id: number; r_multiple: number | null }>(`/api/trades/${id}/review`, { method: "PUT", ...json(body) }),

  positions: (demo: boolean) => req<PositionsResponse>(`/api/positions${demo ? "?demo=true" : ""}`),

  events: () => req<{ events: EventRow[]; upcoming: EventRow[] }>("/api/events"),
  addEvent: (body: { event_date: string; name: string; importance: Importance; memo: string }) =>
    req("/api/events", { method: "POST", ...json(body) }),
  addSampleEvents: () => req("/api/events/sample", { method: "POST" }),
  deleteEvent: (id: number) => req(`/api/events/${id}`, { method: "DELETE" }),
  dailyPnl: () => req<DailyPnl[]>("/api/events/daily-pnl"),

  news: (levels: Importance[]) => req<NewsItem[]>(`/api/news?levels=${levels.join(",")}`),
  pollNews: () => req<{ new_count: number; high_count: number; errors: string[] }>("/api/news/poll", { method: "POST" }),

  stats: (period: Period, markets: Market[], nextDay: boolean) =>
    req<StatsResponse>(`/api/stats?${filterQuery(period, markets)}&next_day=${nextDay}`),
  analyze: (period: Period, markets: Market[], nextDay: boolean) =>
    req<Analysis>("/api/ai/analyze", {
      method: "POST", ...json({ period, markets: markets.join(","), next_day: nextDay }),
    }),
  aiHistory: () => req<Analysis[]>("/api/ai/history"),
};
