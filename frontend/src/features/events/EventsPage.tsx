import { useMemo, useState, type FormEvent } from "react";
import { BellRing, CalendarPlus, ExternalLink, Trash2 } from "lucide-react";
import { api } from "@/api/client";
import { fmtPnl, pnlClass, QUOTE } from "@/lib/format";
import { useAction, useAsync } from "@/lib/hooks";
import type { Importance } from "@/types";
import { DailyPnlChart } from "@/components/charts";
import { Button, Card, Chip, Empty, ImportanceBadge, Segmented, Tag, Unit, useToast } from "@/components/ui";

const today = () => new Date(Date.now() - new Date().getTimezoneOffset() * 60000).toISOString().slice(0, 10);

export function EventsPage() {
  const toast = useToast();
  const { busy, run } = useAction();
  const [levels, setLevels] = useState<Importance[]>(["상", "중"]);
  const events = useAsync(() => api.events(), []);
  const daily = useAsync(() => api.dailyPnl(), []);
  const news = useAsync(() => api.news(levels), [levels.join()]);

  const eventNames = useMemo(() => {
    const m: Record<string, string[]> = {};
    for (const e of events.data?.events ?? []) (m[e.event_date] ??= []).push(e.name);
    return m;
  }, [events.data]);

  const refreshAll = () => { events.reload(); daily.reload(); news.reload(); };

  const poll = () => run("poll", async () => {
    try {
      const r = await api.pollNews();
      toast("ok", `새 헤드라인 ${r.new_count}건 (상 ${r.high_count}건)`);
      if (r.errors.length) toast("err", `일부 소스 실패 ${r.errors.length}개: ${r.errors[0]}`);
      refreshAll();
    } catch (e) {
      toast("err", (e as Error).message);
    }
  });

  const upcoming = events.data?.upcoming ?? [];

  return (
    <div className="flex flex-col gap-4">
      {upcoming.length > 0 && (
        <div className="rounded-xl bg-warn-bg px-4 py-3 text-sm text-warn">
          <b>⏰ 7일 내 이벤트</b>
          <span className="ml-2">{upcoming.map((e) => `${e.event_date.slice(5)} ${e.name}(${e.importance})`).join(" · ")}</span>
        </div>
      )}

      <Card
        title={<span className="flex items-center gap-2"><BellRing className="size-4" />빅이벤트 리스너 (돌발 뉴스)</span>}
        actions={<>
          <div className="flex gap-1">
            {(["상", "중", "하"] as Importance[]).map((l) => (
              <Chip key={l} active={levels.includes(l)}
                onClick={() => setLevels((xs) => (xs.includes(l) ? xs.filter((x) => x !== l) : [...xs, l]))}>{l}</Chip>
            ))}
          </div>
          <Button variant="primary" loading={busy === "poll"} onClick={poll}>지금 뉴스 확인</Button>
        </>}
      >
        <p className="mb-3 text-xs text-muted">
          버튼은 RSS만 확인합니다. 실시간(Tree of Alpha · BWEnews) 감시는 터미널에서 <code className="rounded bg-surface-2 px-1">python -m app.workers.listener</code> 실행.
          '상' + 최근 3시간 기사는 캘린더에 [자동] 등록되고, 텔레그램 설정 시 알림이 갑니다.
        </p>
        {!news.data?.length ? (
          <Empty>감지된 뉴스가 없습니다.</Empty>
        ) : (
          <ul className="max-h-[360px] divide-y divide-line overflow-auto">
            {news.data.map((n) => (
              <li key={n.id} className="flex gap-3 py-2.5">
                <div className="num w-[86px] shrink-0 pt-0.5 text-xs text-muted">{n.published_at?.slice(5) ?? ""}</div>
                <div className="pt-0.5"><ImportanceBadge level={n.importance} /></div>
                <div className="min-w-0 flex-1">
                  {n.summary && <div className="text-sm font-medium">💬 {n.summary}</div>}
                  <a href={n.url ?? undefined} target="_blank" rel="noreferrer"
                    className={`text-sm hover:underline ${n.summary ? "text-muted" : ""}`}>
                    {n.title}{n.url && <ExternalLink className="ml-1 inline size-3 opacity-60" />}
                  </a>
                  <div className="mt-1 flex flex-wrap items-center gap-1.5 text-xs text-muted">
                    <span>{n.source}</span>
                    {n.impact && <Tag tone="accent">{n.impact}</Tag>}
                    {n.keywords?.split(" ").filter(Boolean).slice(0, 5).map((k) => <Tag key={k}>{k}</Tag>)}
                  </div>
                </div>
              </li>
            ))}
          </ul>
        )}
      </Card>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[320px_minmax(0,1fr)]">
        <Card title={<span className="flex items-center gap-2"><CalendarPlus className="size-4" />이벤트 등록</span>}>
          <EventForm onAdded={refreshAll} />
          <Button className="mt-3 w-full" loading={busy === "sample"}
            onClick={() => run("sample", async () => { await api.addSampleEvents(); refreshAll(); })}>
            샘플 이벤트 추가
          </Button>
        </Card>

        <Card title="📅 이벤트 vs 그날 내 손익">
          {!events.data?.events.length ? <Empty>등록된 이벤트가 없습니다.</Empty> : (
            <div className="-mx-1 overflow-x-auto">
              <table className="num w-full min-w-[620px] text-sm">
                <thead>
                  <tr className="border-b border-line text-left text-xs text-muted">
                    <th className="px-2 py-2 font-medium">날짜</th>
                    <th className="px-2 py-2 font-medium">이벤트</th>
                    <th className="px-2 py-2 font-medium">중요도</th>
                    <th className="px-2 py-2 text-right font-medium">매매</th>
                    <th className="whitespace-nowrap px-2 py-2 text-right font-medium">그날 손익<Unit /></th>
                    <th className="w-8" />
                  </tr>
                </thead>
                <tbody>
                  {events.data.events.map((e) => (
                    <tr key={e.id} className="group border-b border-line/60 last:border-0">
                      <td className="whitespace-nowrap px-2 py-2 text-muted">{e.event_date}{e.event_time && <span className="ml-1">{e.event_time}</span>}</td>
                      <td className="px-2 py-2">
                        <div className="flex items-center gap-1.5">
                          {e.source === "auto" && <Tag tone="accent">자동</Tag>}
                          {e.url ? <a href={e.url} target="_blank" rel="noreferrer" className="line-clamp-1 hover:underline">{e.name.replace("[자동] ", "")}</a>
                            : <span className="line-clamp-1">{e.name}</span>}
                        </div>
                        {e.memo && <div className="line-clamp-1 text-xs text-muted">{e.memo}</div>}
                      </td>
                      <td className="px-2 py-2"><ImportanceBadge level={e.importance} /></td>
                      <td className="px-2 py-2 text-right text-muted">{e.trade_count || "–"}</td>
                      <td className={`px-2 py-2 text-right font-medium ${e.trade_count ? pnlClass(e.day_pnl) : "text-muted"}`}>
                        {e.trade_count ? fmtPnl(e.day_pnl) : "–"}</td>
                      <td className="px-1 py-2">
                        <button aria-label="삭제" title="삭제"
                          onClick={() => run(`del${e.id}`, async () => { await api.deleteEvent(e.id); refreshAll(); })}
                          className="rounded p-1 text-muted opacity-60 hover:bg-surface-2 hover:text-crit group-hover:opacity-100">
                          <Trash2 className="size-4" />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      </div>

      <Card title={`일별 손익 (${QUOTE})`}>
        {daily.data?.length ? <DailyPnlChart data={daily.data} eventNames={eventNames} /> : <Empty>매매 내역이 없습니다.</Empty>}
      </Card>
    </div>
  );
}

function EventForm({ onAdded }: { onAdded: () => void }) {
  const toast = useToast();
  const [d, setD] = useState(today());
  const [name, setName] = useState("");
  const [imp, setImp] = useState<Importance>("상");
  const [memo, setMemo] = useState("");
  const [saving, setSaving] = useState(false);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (!name.trim()) return;
    setSaving(true);
    try {
      await api.addEvent({ event_date: d, name: name.trim(), importance: imp, memo });
      setName(""); setMemo("");
      onAdded();
    } catch (err) {
      toast("err", (err as Error).message);
    } finally {
      setSaving(false);
    }
  };

  return (
    <form onSubmit={submit} className="flex flex-col gap-3">
      <label className="text-sm">날짜<input type="date" value={d} onChange={(e) => setD(e.target.value)} className="input mt-1" required /></label>
      <label className="text-sm">이벤트명<input value={name} onChange={(e) => setName(e.target.value)} placeholder="FOMC, CPI, 토큰 언락…" className="input mt-1" required /></label>
      <div className="text-sm">중요도
        <div className="mt-1"><Segmented value={imp} onChange={setImp}
          options={[{ value: "상", label: "상" }, { value: "중", label: "중" }, { value: "하", label: "하" }]} /></div>
      </div>
      <label className="text-sm">메모<input value={memo} onChange={(e) => setMemo(e.target.value)} className="input mt-1" /></label>
      <Button type="submit" variant="primary" loading={saving} disabled={!name.trim()}>등록</Button>
    </form>
  );
}
