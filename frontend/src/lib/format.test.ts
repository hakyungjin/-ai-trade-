import { describe, expect, it } from "vitest";
import { baseSymbol, calcR, fmtHolding, fmtPct, fmtPnl, fmtPrice, fmtR, fmtUsdt, pnlClass } from "@/lib/format";

describe("format", () => {
  it("price uses magnitude-based decimals", () => {
    expect(fmtPrice(95123.456789)).toBe("95,123.46");
    expect(fmtPrice(187.997412)).toBe("187.9974");
    expect(fmtPrice(0.000123456)).toBe("0.000123");
    expect(fmtPrice(null)).toBe("–");
  });
  it("signed values", () => {
    expect(fmtPnl(18.5)).toBe("+18.50");
    expect(fmtPnl(-130.39)).toBe("−130.39");
    expect(fmtPnl(0)).toBe("0.00");
    expect(fmtPct(-0.8)).toBe("−0.80%");
    expect(fmtR(2)).toBe("+2.00R");
    expect(fmtPnl(Number.NaN)).toBe("–");
  });
  it("USDT unit and base symbol", () => {
    expect(fmtUsdt(-121.86)).toBe("−121.86 USDT");
    expect(fmtUsdt(null)).toBe("–");
    expect(baseSymbol("BTC-USDT-SWAP")).toBe("BTC");
    expect(baseSymbol("ETH-USDT")).toBe("ETH");
  });
  it("holding time", () => {
    expect(fmtHolding(42.4)).toBe("42분");
    expect(fmtHolding(82)).toBe("1시간 22분");
    expect(fmtHolding(2220)).toBe("1일 13시간");
    expect(fmtHolding(null)).toBe("–");
  });
  it("pnl class", () => {
    expect(pnlClass(1)).toBe("text-up");
    expect(pnlClass(-1)).toBe("text-down");
    expect(pnlClass(0)).toBe("text-muted");
  });
  it("calcR matches backend", () => {
    expect(calcR(100, 110, "long", 95)).toBe(2);
    expect(calcR(100, 90, "short", 105)).toBe(2);
    expect(calcR(100, 110, "long", 105)).toBeNull();
    expect(calcR(100, 110, "long", null)).toBeNull();
  });
});
