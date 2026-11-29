export type Period = "all" | "7d" | "30d" | "90d";
export type Market = "swap" | "spot";
export type Importance = "상" | "중" | "하";

export interface Trade {
  id: number;
  trade_key: string;
  traded_at: string;
  opened_at: string | null;
  symbol: string;
  market: Market;
  side: "long" | "short";
  entry_price: number | null;
  exit_price: number | null;
  qty: number | null;
  pnl: number;
  pnl_pct: number | null;
  holding_min: number | null;
  leverage: number | null;
  roe_pct: number | null;
  stop_price: number | null;
  r_multiple: number | null;
  source: string;
  tags: string;
  rule_followed: "O" | "X" | "";
  memo: string;
  reviewed_at: string | null;
}

export interface TradesResponse {
  trades: Trade[];
  summary: { count: number; unreviewed: number; total_pnl: number };
}

export interface EventRow {
  id: number;
  event_date: string;
  event_time: string | null;
  name: string;
  importance: Importance;
  memo: string;
  source: "manual" | "auto";
  url: string | null;
  trade_count: number;
  day_pnl: number;
}

export interface DailyPnl {
  date: string;
  count: number;
  pnl: number;
  is_event: boolean;
}

export interface NewsItem {
  id: number;
  uid: string;
  source: string;
  title: string;
  url: string | null;
  published_at: string | null;
  importance: Importance;
  keywords: string | null;
  summary: string | null;
  impact: string | null;
}

export interface Summary {
  trades: number;
  win_rate: number;
  payoff_ratio: number | null;
  avg_win: number;
  avg_loss: number;
  total_pnl: number;
  avg_r: number | null;
  r_trades: number;
  avg_holding_min: number | null;
}

export interface GroupRow extends Summary {
  key: string;
}

export interface Stats {
  overall: Summary & {
    max_consecutive_losses?: number;
    max_drawdown?: number;
    total_r?: number | null;
    stop_overrun_trades?: number;
  };
  by_tag?: GroupRow[];
  by_side?: GroupRow[];
  by_symbol?: GroupRow[];
  by_rule?: GroupRow[];
  by_holding_time?: GroupRow[];
  event_vs_normal?: {
    window: string;
    event_day: Summary;
    high_importance_event_day: Summary;
    normal_day: Summary;
  };
}

export interface StatsResponse {
  stats: Stats;
  cumulative: { t: string; pnl: number; cum: number }[];
  memos: string[];
}

export interface Analysis {
  id: number;
  created_at: string;
  period: string;
  provider: string;
  result: string;
}

export interface Position {
  symbol: string;
  side: "long" | "short";
  contracts: number;
  notional: number;
  entry_price: number | null;
  mark_price: number | null;
  liq_price: number | null;
  liq_distance_pct: number | null;
  upl: number;
  roe_pct: number;
  leverage: number | null;
  margin_mode: string;
  margin: number | null;
  opened_at: string;
  holding_min: number;
}

export interface SpotHolding {
  coin: string;
  amount: number | null;
  value: number;
  avg_price: number | null;
  upl: number | null;
  upl_pct: number | null;
}

export interface PositionsResponse {
  positions: Position[];
  skipped_non_usdt: string[];
  account: { total_equity: number; usdt_equity: number; usdt_available: number; upl_total: number };
  spot: SpotHolding[];
  fetched_at: string;
  demo?: boolean;
}
