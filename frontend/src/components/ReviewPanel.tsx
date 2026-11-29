import { useEffect, useState } from "react";
import { X } from "lucide-react";
import { api } from "../api";
import { baseSymbol, calcR, fmtHolding, fmtPct, fmtPnl, fmtPrice, fmtR, pnlClass, QUOTE } from "../format";
import type { Trade } from "../types";
import { Button, Chip, ErrorBox, Segmented, Unit, useToast } from "./ui";

export const PRESET_TAGS = ["#돌파", "#지지저항", "#추세추종", "#역추세", "#뉴스매매", "#뇌동매매"];

export function ReviewPanel({ trade, onSaved, onClose }: { trade: Trade; onSaved: () => void; onClose: () => void }) {
  const toast = useToast();
  const [tags, setTags] = useState<string[]>([]);
  const [custom, setCustom] = useState("");
  const [rule, setRule] = useState<"O" | "X" | "">("");
  const [stop, setStop] = useState("");
  const [memo, setMemo] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {  // 다른 매매 선택 시 폼 초기화
    setTags(trade.tags ? trade.tags.split(/\s+/).filter(Boolean) : []);
    setRule(trade.rule_followed || "");
    setStop(trade.stop_price ? String(trade.stop_price) : "");
    setMemo(trade.memo || "");
    setCustom("");
    setError(null);
  }, [trade]);

  const stopNum = stop ? Number(stop) : null;
  const rPreview = calcR(trade.entry_price, trade.exit_price, trade.side, stopNum);
  const stopInvalid = stopNum != null && stopNum > 0 && rPreview == null;
  const allTags = [...new Set([...PRESET_TAGS, ...tags])];

  const toggle = (t: string) => setTags((xs) => (xs.includes(t) ? xs.filter((x) => x !== t) : [...xs, t]));
  const addCustom = () => {
    const add = custom.split(/[\s,]+/).filter(Boolean).map((t) => (t.startsWith("#") ? t : `#${t}`));
    setTags((xs) => [...new Set([...xs, ...add])]);
    setCustom("");
  };

  const save = async () => {
    setSaving(true);
    setError(null);
    try {
      const pending = custom.trim()
        ? custom.split(/[\s,]+/).filter(Boolean).map((t) => (t.startsWith("#") ? t : `#${t}`)) : [];
      const res = await api.saveReview(trade.id, {
        tags: [...tags, ...pending], rule_followed: rule, memo, stop_price: stopNum || null,
      });
      toast("ok", `복기 저장${res.r_multiple != null ? ` · ${fmtR(res.r_multiple)}` : ""}`);
      onSaved();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <span className="font-semibold">{baseSymbol(trade.symbol)}</span>
            <span className="text-xs text-muted">{QUOTE} {trade.market === "swap" ? "선물" : "현물"}</span>
            <SideBadge side={trade.side} />
            {trade.leverage && trade.leverage > 1 ? <span className="text-xs text-muted">{trade.leverage}x</span> : null}
          </div>
          <div className="mt-0.5 text-xs text-muted">{trade.opened_at ?? "?"} → {trade.traded_at}</div>
        </div>
        <button onClick={onClose} className="rounded-md p-1 text-muted hover:bg-surface-2 hover:text-ink" aria-label="닫기">
          <X className="size-4" />
        </button>
      </div>

      <dl className="num grid grid-cols-2 gap-x-4 gap-y-2 rounded-lg bg-surface-2 p-3 text-sm">
        <Item k="진입가" v={<>{fmtPrice(trade.entry_price)}<Unit /></>} />
        <Item k="청산가" v={<>{fmtPrice(trade.exit_price)}<Unit /></>} />
        <Item k="손익" v={<span className={pnlClass(trade.pnl)}>{fmtPnl(trade.pnl)}<Unit /></span>} />
        <Item k="수익률 / ROE" v={<span className={pnlClass(trade.pnl_pct)}>{fmtPct(trade.pnl_pct)}{trade.roe_pct != null && trade.leverage && trade.leverage > 1 ? ` / ${fmtPct(trade.roe_pct)}` : ""}</span>} />
        <Item k="보유" v={fmtHolding(trade.holding_min)} />
        <Item k={trade.market === "swap" ? "수량 (계약)" : `수량 (${baseSymbol(trade.symbol)})`} v={trade.qty ?? "–"} />
      </dl>

      <Field label="진입 근거 태그">
        <div className="flex flex-wrap gap-1.5">
          {allTags.map((t) => <Chip key={t} active={tags.includes(t)} onClick={() => toggle(t)}>{t}</Chip>)}
        </div>
        <input
          value={custom} onChange={(e) => setCustom(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); addCustom(); } }}
          placeholder="태그 직접 추가 후 Enter (예: 눌림목 스캘핑)"
          className="input mt-2"
        />
      </Field>

      <Field label="원칙 준수">
        <Segmented value={rule} onChange={setRule}
          options={[{ value: "O", label: "O 지킴" }, { value: "X", label: "X 어김" }, { value: "", label: "미입력" }]} />
      </Field>

      <Field label={`계획했던 손절가 (${QUOTE})`}>
        <div className="flex items-center gap-3">
          <input type="number" step="any" inputMode="decimal" value={stop} onChange={(e) => setStop(e.target.value)}
            placeholder={trade.side === "long" ? `진입가 ${fmtPrice(trade.entry_price)}보다 아래` : `진입가 ${fmtPrice(trade.entry_price)}보다 위`}
            className={`input num flex-1 ${stopInvalid ? "!border-crit" : ""}`} />
          <span className={`num w-20 text-right text-sm font-semibold ${stopInvalid ? "text-crit" : pnlClass(rPreview)}`}>
            {stopInvalid ? "방향 오류" : rPreview != null ? fmtR(rPreview) : ""}
          </span>
        </div>
        <p className="mt-1 text-xs text-muted">R = 실제 가격 이동 ÷ (진입가~손절가 거리)</p>
      </Field>

      <Field label="한 줄 메모">
        <textarea value={memo} onChange={(e) => setMemo(e.target.value)} rows={2} maxLength={500}
          placeholder="예: 손절 라인 지킴 / 추격 매수함" className="input resize-y" />
      </Field>

      {error && <ErrorBox>{error}</ErrorBox>}
      <Button variant="primary" onClick={save} loading={saving} disabled={stopInvalid}>복기 저장</Button>
    </div>
  );
}

function Item({ k, v }: { k: string; v: React.ReactNode }) {
  return (
    <div>
      <dt className="text-xs text-muted">{k}</dt>
      <dd className="font-medium">{v}</dd>
    </div>
  );
}

function Field({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <div>
      <div className="mb-1.5 flex items-baseline justify-between gap-2">
        <span className="text-sm font-medium">{label}</span>
        {hint && <span className="text-xs text-muted">{hint}</span>}
      </div>
      {children}
    </div>
  );
}

export function SideBadge({ side }: { side: "long" | "short" }) {
  return (
    <span className={`rounded px-1.5 py-0.5 text-xs font-semibold ${side === "long" ? "bg-up/15 text-up" : "bg-down/15 text-down"}`}>
      {side === "long" ? "롱" : "숏"}
    </span>
  );
}
