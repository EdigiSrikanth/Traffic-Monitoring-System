import { useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import type { EChartsOption } from "echarts";
import { api, errorText, fmtClock, fmtNum, fmtTime, withKey } from "../api";
import { SEQ_BLUE, T, classColor, seriesColor, sortClasses } from "../colors";
import { Chart, xAxisCat, xAxisVal, yAxisCat, yAxisVal } from "../components/Chart";
import { ClassLabel, ErrorBox, EVENT_LABEL, Tile } from "../components/ui";

type Interval = "1m" | "5m" | "15m" | "1h";

export default function Analytics() {
  const { id = "" } = useParams();
  const [interval, setInterval_] = useState<Interval>("1m");
  const [line, setLine] = useState<string>("");
  const [dir, setDir] = useState<string>("");
  const [sum, setSum] = useState<any>(null);
  const [flow, setFlow] = useState<any[]>([]);
  const [lines, setLines] = useState<any[]>([]);
  const [linesAll, setLinesAll] = useState<any[]>([]);
  const [zones, setZones] = useState<any[]>([]);
  const [hist, setHist] = useState<any>(null);
  const [veh, setVeh] = useState<any[]>([]);
  const [cfg, setCfg] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [minSpeed, setMinSpeed] = useState("");

  useEffect(() => {
    Promise.all([
      api(`/api/cameras/${id}/summary`), api(`/api/cameras/${id}`), api(`/api/cameras/${id}/lines?interval=all`),
      api(`/api/cameras/${id}/speed-hist?bin_kmh=5`),
    ]).then(([s, c, la, h]) => {
      setSum(s);
      setCfg(c.config);
      setLinesAll(la);
      setHist(h);
    }).catch((e) => setError(errorText(e)));
  }, [id]);

  useEffect(() => {
    Promise.all([
      api(`/api/cameras/${id}/flow?interval=${interval}`), api(`/api/cameras/${id}/lines?interval=${interval}`),
      api(`/api/cameras/${id}/zones?interval=${interval}`),
    ]).then(([f, l, z]) => {
      setFlow(f);
      setLines(l);
      setZones(z);
    }).catch((e) => setError(errorText(e)));
  }, [id, interval]);

  useEffect(() => {
    api(`/api/cameras/${id}/vehicles?limit=300${minSpeed ? `&min_speed=${minSpeed}` : ""}`).then(setVeh).catch(() => {});
  }, [id, minSpeed]);

  const lineIds: string[] = cfg?.lines?.map((l: any) => l.id) ?? [];
  const dirLabel = (lid: string, d: string) => {
    const l = cfg?.lines?.find((x: any) => x.id === lid);
    return l ? (d === "in" ? l.in_direction_label : l.out_direction_label) : d;
  };

  if (error) return <ErrorBox error={error} />;
  if (!sum || !cfg) return <div className="empty">Loading…</div>;
  const noData = !sum.range?.start;
  const v = sum.vehicles ?? {};
  const openEvents = (sum.events ?? []).reduce((a: number, e: any) => a + e.open, 0);

  return (
    <>
      <div className="page-head">
        <div>
          <h1>{cfg.name || id} · Analytics</h1>
          <div className="sub">
            {noData ? "No results yet" : <>Data from {fmtTime(sum.range.start)} to {fmtTime(sum.range.end)}</>}
          </div>
        </div>
        <div className="grow" />
        <Link className="btn" to={`/cameras/${id}/run`}>Run view</Link>
        <Link className="btn" to={`/cameras/${id}/setup`}>Setup</Link>
      </div>
      {noData ? (
        <div className="card empty">
          Process this video first. <Link to={`/cameras/${id}/run`}>Go to Run</Link>
        </div>
      ) : (
        <>
          <div className="grid g6">
            <Tile label="Vehicles" value={v.vehicles ?? 0} note={v.persons ? `${v.persons} pedestrians` : undefined} />
            <Tile label="Average speed" value={fmtNum(v.avg_kmh)} unit="km/h" note={sum.last_run?.speed_note ?? "per-vehicle median"} />
            <Tile label="85th percentile speed" value={fmtNum(v.p85_kmh)} unit="km/h" />
            <Tile label="Peak flow" value={fmtNum(sum.peak?.peak_flow_vph, 0)} unit="veh/h" note="busiest minute, one line+direction" />
            <Tile label="Peak PCU flow" value={fmtNum(sum.peak?.peak_pcu_vph, 0)} unit="PCU/h" />
            <Tile label="Open events" value={openEvents} note={<Link to="/events">view events</Link>} />
          </div>

          <div className="card mt">
            <div className="row" style={{ marginBottom: 10 }}>
              <h2 style={{ margin: 0, flex: 1 }}>Traffic volume over time</h2>
              <select value={line} onChange={(e) => { setLine(e.target.value); setDir(""); }}>
                <option value="">All lines</option>
                {lineIds.map((l) => <option key={l} value={l}>{l}</option>)}
              </select>
              <select value={dir} onChange={(e) => setDir(e.target.value)} disabled={!line}>
                <option value="">Both directions</option>
                {line && ["in", "out"].map((d) => <option key={d} value={d}>{dirLabel(line, d)}</option>)}
              </select>
              <select value={interval} onChange={(e) => setInterval_(e.target.value as Interval)}>
                <option value="1m">per minute</option><option value="5m">per 5 min</option>
                <option value="15m">per 15 min</option><option value="1h">per hour</option>
              </select>
            </div>
            <VolumeChart flow={flow.filter((r) => (!line || r.line_id === line) && (!dir || r.direction === dir))} />
          </div>

          <div className="grid g2 mt">
            <div className="card">
              <h2>Vehicles by class</h2>
              <ClassChart rows={(sum.by_class ?? []).filter((r: any) => r.cls !== "person")} />
            </div>
            <div className="card">
              <h2>Speed distribution {hist?.n ? <span className="sub">({hist.n} vehicles)</span> : null}</h2>
              {hist?.n ? <SpeedHist hist={hist} limit={cfg.speed.limit_kmh} /> : <div className="empty">No speeds (calibrate in Setup to measure km/h)</div>}
            </div>
          </div>

          <div className="card mt">
            <h2>Line metrics (whole video)</h2>
            <LineTable rows={linesAll} dirLabel={dirLabel} />
          </div>

          <div className="grid g2 mt">
            <div className="card">
              <h2>Space-mean speed per line</h2>
              <LineSeriesChart rows={lines} field="sms_kmh" unit="km/h" dirLabel={dirLabel} />
            </div>
            <div className="card">
              <h2>Flow rate per line</h2>
              <LineSeriesChart rows={lines} field="flow_vph" unit="veh/h" dirLabel={dirLabel} />
            </div>
          </div>

          {cfg.zones.length > 0 && (
            <div className="grid g2 mt">
              <div className="card">
                <h2>Zone occupancy (average vehicles inside)</h2>
                <ZoneChart rows={zones} />
              </div>
              <div className="card">
                <h2>Turning movements (origin → destination)</h2>
                {sum.od?.length ? <ODMatrix rows={sum.od} /> : <div className="empty">Needs zones of kind “arm”; no vehicle moved between two arms.</div>}
              </div>
            </div>
          )}

          <div className="grid g2 mt">
            <div className="card">
              <h2>Events</h2>
              {(sum.events ?? []).length === 0 ? <div className="sub">None</div> : (
                <table>
                  <thead><tr><th>Type</th><th className="num">Count</th><th className="num">Open</th></tr></thead>
                  <tbody>{sum.events.map((e: any) => (
                    <tr key={e.type}><td>{EVENT_LABEL[e.type] ?? e.type}</td><td className="num">{e.n}</td><td className="num">{e.open}</td></tr>
                  ))}</tbody>
                </table>
              )}
            </div>
            <div className="card">
              <h2>Export CSV</h2>
              <div className="row">
                {["crossings", "vehicles", "flow_1m", "line_1m", "zone_1m", "events"].map((k) => (
                  <a key={k} className="btn" href={withKey(`/api/export/${id}.csv?kind=${k}`)}>{k}</a>
                ))}
              </div>
              <div className="sub mt">crossings = one row per line crossing; vehicles = one row per tracked vehicle; *_1m = per-minute bins.</div>
            </div>
          </div>

          <div className="card mt">
            <div className="row" style={{ marginBottom: 10 }}>
              <h2 style={{ margin: 0, flex: 1 }}>Vehicles (latest {veh.length})</h2>
              <label className="row sub">Min speed <input type="number" value={minSpeed} onChange={(e) => setMinSpeed(e.target.value)} style={{ width: 70 }} /> km/h</label>
            </div>
            <div style={{ maxHeight: 360, overflow: "auto" }}>
              <table>
                <thead><tr><th>Left view at</th><th>Track</th><th>Class</th><th className="num">Median km/h</th><th className="num">p95 km/h</th><th>From</th><th>To</th><th className="num">Seen (s)</th></tr></thead>
                <tbody>{veh.map((r) => (
                  <tr key={`${r.track_id}-${r.end_ts}`}>
                    <td className="sub">{fmtClock(r.end_ts)}</td><td>#{r.track_id}</td><td><ClassLabel cls={r.cls} /></td>
                    <td className="num">{fmtNum(r.median_kmh)}</td><td className="num">{fmtNum(r.max_kmh)}</td>
                    <td className="sub">{r.origin_zone ?? "–"}</td><td className="sub">{r.dest_zone ?? "–"}</td>
                    <td className="num">{fmtNum(r.duration_s)}</td>
                  </tr>
                ))}</tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </>
  );
}

// ------------------------------------------------------------------ charts
function VolumeChart({ flow }: { flow: any[] }) {
  const opt = useMemo<EChartsOption>(() => {
    const buckets = [...new Set(flow.map((r) => r.bucket))].sort();
    const classes = sortClasses([...new Set(flow.map((r) => r.cls))]);
    return {
      xAxis: xAxisCat(buckets.map(fmtClock)),
      yAxis: yAxisVal("vehicles"),
      legend: { data: classes },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      series: classes.map((c) => ({
        name: c, type: "bar", stack: "v", barMaxWidth: 36,
        itemStyle: { color: classColor(c), borderColor: T.surface, borderWidth: 1 },
        data: buckets.map((b) => flow.filter((r) => r.bucket === b && r.cls === c).reduce((a, r) => a + r.volume, 0)),
      })),
    };
  }, [flow]);
  if (!flow.length) return <div className="empty">No crossings in this selection.</div>;
  return <Chart option={opt} />;
}

function ClassChart({ rows }: { rows: any[] }) {
  const opt = useMemo<EChartsOption>(() => {
    const sorted = sortClasses(rows.map((r) => r.cls)).reverse();
    return {
      grid: { left: 100, right: 40, top: 10, bottom: 44 },
      xAxis: xAxisVal("vehicles"),
      yAxis: yAxisCat(sorted),
      legend: { show: false },
      tooltip: { trigger: "item", formatter: (p: any) => `${p.name}: ${p.value} vehicles` },
      series: [{
        type: "bar", barMaxWidth: 22,
        data: sorted.map((c) => ({ value: rows.find((r) => r.cls === c)?.n ?? 0, itemStyle: { color: classColor(c), borderRadius: [0, 4, 4, 0] } })),
        label: { show: true, position: "right", color: T.text2, fontSize: 11 },
      }],
    };
  }, [rows]);
  if (!rows.length) return <div className="empty">No vehicles</div>;
  return <Chart option={opt} height={Math.max(160, rows.length * 34 + 40)} />;
}

function SpeedHist({ hist, limit }: { hist: any; limit: number }) {
  const opt = useMemo<EChartsOption>(() => {
    const classes = sortClasses(Object.keys(hist.series));
    const binOf = (v: number) => hist.bins[Math.min(hist.bins.length - 1, Math.floor(v / 5))];
    return {
      xAxis: xAxisCat(hist.bins, "km/h"),
      yAxis: yAxisVal("vehicles"),
      legend: { data: classes },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      series: classes.map((c, i) => ({
        name: c, type: "bar", stack: "s", barCategoryGap: "12%",
        itemStyle: { color: classColor(c), borderColor: T.surface, borderWidth: 1 },
        data: hist.series[c],
        ...(i === 0 ? {
          markLine: {
            symbol: "none", silent: true, label: { color: T.text2, fontSize: 11, formatter: "{b}" },
            data: [
              { name: `85th pct ${hist.p85.toFixed(0)} km/h`, xAxis: binOf(hist.p85), lineStyle: { color: T.text2, type: "dashed" } },
              { name: `limit ${limit}`, xAxis: binOf(limit), lineStyle: { color: "#d03b3b", type: "solid" } },
            ],
          },
        } : {}),
      })),
    };
  }, [hist, limit]);
  return <Chart option={opt} />;
}

function LineSeriesChart({ rows, field, unit, dirLabel }: { rows: any[]; field: string; unit: string; dirLabel: (l: string, d: string) => string }) {
  const opt = useMemo<EChartsOption>(() => {
    const buckets = [...new Set(rows.map((r) => r.bucket))].sort();
    const keys = [...new Set(rows.map((r) => `${r.line_id}|${r.direction}`))].sort();
    return {
      xAxis: xAxisCat(buckets.map(fmtClock)),
      yAxis: yAxisVal(unit),
      legend: { data: keys.map((k) => { const [l, d] = k.split("|"); return `${l} ${dirLabel(l, d)}`; }) },
      series: keys.map((k, i) => {
        const [l, d] = k.split("|");
        return {
          name: `${l} ${dirLabel(l, d)}`, type: "line", connectNulls: false, symbolSize: 8, lineStyle: { width: 2 },
          itemStyle: { color: seriesColor(i) },
          data: buckets.map((b) => {
            const r = rows.find((x) => x.bucket === b && x.line_id === l && x.direction === d);
            return r && r[field] != null ? +r[field].toFixed(1) : null;
          }),
        };
      }),
    };
  }, [rows, field, unit, dirLabel]);
  if (!rows.some((r) => r[field] != null)) return <div className="empty">No data</div>;
  return <Chart option={opt} height={260} />;
}

function ZoneChart({ rows }: { rows: any[] }) {
  const opt = useMemo<EChartsOption>(() => {
    const buckets = [...new Set(rows.map((r) => r.bucket))].sort();
    const zs = [...new Set(rows.map((r) => r.zone_id))].sort();
    return {
      xAxis: xAxisCat(buckets.map(fmtClock)),
      yAxis: yAxisVal("vehicles in zone"),
      legend: { data: zs },
      series: zs.map((z, i) => ({
        name: z, type: "line", symbolSize: 8, lineStyle: { width: 2 }, itemStyle: { color: seriesColor(i) },
        data: buckets.map((b) => { const r = rows.find((x) => x.bucket === b && x.zone_id === z); return r ? +r.mean_occ.toFixed(2) : null; }),
      })),
    };
  }, [rows]);
  if (!rows.length) return <div className="empty">No data</div>;
  return (
    <>
      <Chart option={opt} height={240} />
      <table className="mt">
        <thead><tr><th>Zone</th><th className="num">Avg inside</th><th className="num">Max inside</th><th className="num">Density (veh/km)</th><th className="num">Queue avg / max (m)</th></tr></thead>
        <tbody>
          {[...new Set(rows.map((r) => r.zone_id))].map((z) => {
            const rs = rows.filter((r) => r.zone_id === z);
            const avg = (f: string) => { const v = rs.map((r) => r[f]).filter((x) => x != null); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
            const max = (f: string) => { const v = rs.map((r) => r[f]).filter((x) => x != null); return v.length ? Math.max(...v) : null; };
            return (
              <tr key={z}><td>{z}</td><td className="num">{fmtNum(avg("mean_occ"))}</td><td className="num">{max("max_occ") ?? "–"}</td>
                <td className="num">{fmtNum(avg("density_vpkm"))}</td><td className="num">{fmtNum(avg("queue_m"))} / {fmtNum(max("queue_max_m"))}</td></tr>
            );
          })}
        </tbody>
      </table>
    </>
  );
}

function ODMatrix({ rows }: { rows: any[] }) {
  const { origins, dests, cells, max } = useMemo(() => {
    const origins = [...new Set(rows.map((r) => r.origin_zone))].sort();
    const dests = [...new Set(rows.map((r) => r.dest_zone))].sort();
    const cells: Record<string, { n: number; by: Record<string, number> }> = {};
    for (const r of rows) {
      const k = `${r.origin_zone}|${r.dest_zone}`;
      cells[k] ??= { n: 0, by: {} };
      cells[k].n += r.n;
      cells[k].by[r.cls] = (cells[k].by[r.cls] ?? 0) + r.n;
    }
    return { origins, dests, cells, max: Math.max(1, ...Object.values(cells).map((c) => c.n)) };
  }, [rows]);
  const shade = (n: number) => SEQ_BLUE[Math.min(SEQ_BLUE.length - 1, Math.floor((n / max) * (SEQ_BLUE.length - 1)))];
  return (
    <table>
      <thead><tr><th>From \ To</th>{dests.map((d) => <th key={d} className="num">{d}</th>)}<th className="num">Total</th></tr></thead>
      <tbody>
        {origins.map((o) => (
          <tr key={o}>
            <td>{o}</td>
            {dests.map((d) => {
              const c = cells[`${o}|${d}`];
              return (
                <td key={d} className="num" title={c ? Object.entries(c.by).map(([k, v]) => `${k}: ${v}`).join(", ") : ""}
                  style={c ? { background: shade(c.n), color: c.n / max > 0.5 ? "#0b0b0b" : T.text } : {}}>
                  {c?.n ?? ""}
                </td>
              );
            })}
            <td className="num"><b>{dests.reduce((a, d) => a + (cells[`${o}|${d}`]?.n ?? 0), 0)}</b></td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function LineTable({ rows, dirLabel }: { rows: any[]; dirLabel: (l: string, d: string) => string }) {
  if (!rows.length) return <div className="empty">No line data</div>;
  return (
    <table>
      <thead>
        <tr>
          <th>Line</th><th>Direction</th><th className="num">Vehicles</th><th className="num">PCU</th>
          <th className="num">Flow (veh/h)</th><th className="num">PCU/h</th><th className="num">Space-mean speed</th>
          <th className="num">85th pct speed</th><th className="num">Avg headway (s)</th><th className="num">v/c</th>
          <th>LOS</th><th className="num">Congestion index</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.line_id + r.direction}>
            <td>{r.line_id}</td><td className="sub">{dirLabel(r.line_id, r.direction)}</td>
            <td className="num">{r.volume}</td><td className="num">{fmtNum(r.pcu)}</td>
            <td className="num">{fmtNum(r.flow_vph, 0)}</td><td className="num">{fmtNum(r.pcu_vph, 0)}</td>
            <td className="num">{fmtNum(r.sms_kmh)}</td><td className="num">{fmtNum(r.p85_kmh)}</td>
            <td className="num">{fmtNum(r.mean_headway_s)}</td><td className="num">{fmtNum(r.vc_ratio, 2)}</td>
            <td>{r.los ?? <span className="sub" title="set a capacity on the line in Setup">–</span>}</td>
            <td className="num">{fmtNum(r.congestion_index, 2)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
