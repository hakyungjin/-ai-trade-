/** 숫자 표시 규칙 (표/카드 공통). null·NaN은 '–'. */
const isNum = (v: number | null | undefined): v is number => typeof v === "number" && Number.isFinite(v);

export function fmtPrice(v: number | null | undefined): string {
  if (!isNum(v)) return "–";
  const a = Math.abs(v);
  const digits = a >= 1000 ? 2 : a >= 1 ? 4 : 6;
  return v.toLocaleString("en-US", { minimumFractionDigits: 0, maximumFractionDigits: digits });
}

export function fmtSigned(v: number | null | undefined, digits = 2, suffix = ""): string {
  if (!isNum(v)) return "–";
  const s = Math.abs(v).toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  return `${v > 0 ? "+" : v < 0 ? "−" : ""}${s}${suffix}`;
}

export const QUOTE = "USDT"; // 모든 가격·손익 단위 (백엔드도 USDT 페어만 가져옴)

export const fmtPnl = (v: number | null | undefined) => fmtSigned(v, 2);
/** 손익 + 단위 (툴팁·토스트 등 문장 안에서) */
export const fmtUsdt = (v: number | null | undefined) => (typeof v === "number" && Number.isFinite(v) ? `${fmtPnl(v)} ${QUOTE}` : "–");
/** BTC-USDT-SWAP → BTC */
export const baseSymbol = (sym: string) => sym.split("-")[0];
export const fmtPct = (v: number | null | undefined) => fmtSigned(v, 2, "%");
export const fmtR = (v: number | null | undefined) => fmtSigned(v, 2, "R");

export function fmtNum(v: number | null | undefined, digits = 2): string {
  if (!isNum(v)) return "–";
  return v.toLocaleString("en-US", { maximumFractionDigits: digits });
}

export function fmtHolding(min: number | null | undefined): string {
  if (!isNum(min)) return "–";
  const m = Math.round(min);
  if (m < 60) return `${m}분`;
  if (m < 1440) return `${Math.floor(m / 60)}시간 ${m % 60}분`;
  return `${Math.floor(m / 1440)}일 ${Math.floor((m % 1440) / 60)}시간`;
}

/** 손익 부호 → CSS 클래스 */
export function pnlClass(v: number | null | undefined): string {
  if (!isNum(v) || v === 0) return "text-muted";
  return v > 0 ? "text-up" : "text-down";
}

/** R 배수 계산 (백엔드 app.services.analytics.calc_r 과 동일) */
export function calcR(entry: number | null, exit: number | null, side: string, stop: number | null): number | null {
  if (!stop || !entry || exit == null) return null;
  const risk = side === "long" ? entry - stop : stop - entry;
  if (risk <= 0) return null;
  const move = side === "long" ? exit - entry : entry - exit;
  return Math.round((move / risk) * 100) / 100;
}
