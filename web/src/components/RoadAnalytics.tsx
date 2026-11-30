// Analytics page sections for the two road-usage features, kept separate:
//   DensityHeatmapAnalytics  the automatic density heatmap (heat.json): where the road was busy
//   LaneAnalytics            the lanes drawn in Setup (lanes.json): per-lane counts, density over
//                            time, density bands, vehicle types and lane-to-lane movements
import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import type { EChartsOption } from "echarts";
import { api, withKey } from "../api";
import { T, classColor, sortClasses } from "../colors";
import { Chart, xAxisCat, xAxisVal, yAxisCat, yAxisVal } from "./Chart";
import { Tile } from "./ui";
import { HEAT_RGB, HEAT_HEX } from "../overlay/heatScale";
import { CELL_EDGE, CELL_FILL, CELL_LEVEL_STEP, cellEdgeRgb, HeatHeader, hexLevel } from "../overlay/heat";
import type { LanesData } from "../overlay/lanes";

const BAND = ["Light", "Moderate", "Heavy"];
const pct = (x: number | null | undefined, d = 0) => (x == null ? "–" : `${(x * 100).toFixed(d)} %`);
const fmt = (x: number | null | undefined, d = 0) => (x == null ? "–" : x.toFixed(d));

// ------------------------------------------------------------------ density heatmap
export function DensityHeatmapAnalytics({ cam }: { cam: string }) {
  const [head, setHead] = useState<HeatHeader | null | undefined>(undefined);
  const [epoch, setEpoch] = useState(0);
  const [hi, setHi] = useState<number | null>(null);
  const cv = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    api<HeatHeader>(`/api/cameras/${cam}/overlay/heat`).then((h) => {
      setHead(h);
      const best = [...h.epochs].sort((a, b) => ((b.cells ?? b.hex)?.hexes.length ?? 0) - ((a.cells ?? a.hex)?.hexes.length ?? 0))[0];
      if (best) setEpoch(best.id);
    }).catch(() => setHead(null));
  }, [cam]);

  const ep = head?.epochs.find((e) => e.id === epoch);
  const layer = ep?.cells ?? ep?.hex;           // the Density view honeycomb (older runs: the 5 m one)
  const hexes = layer?.hexes ?? [];
  const sc = head?.heat_scale;
  const [d0, d1] = sc?.density ?? [0.15, 0.4];
  const band = (v: number) => (v < d0 ? 0 : v < d1 ? 1 : 2);
  const stats = useMemo(() => {
    const vals = hexes.filter((h) => h[5] != null);
    const w = vals.reduce((a, h) => a + h[3], 0) || 1;
    const share = [0, 0, 0];
    vals.forEach((h) => (share[band(h[5]!)] += 1));
    const hist = Array.from({ length: 12 }, () => 0);
    vals.forEach((h) => (hist[Math.min(11, Math.floor((h[5]! * 100) / 5))] += 1));
    return {
      n: vals.length, share: share.map((x) => x / Math.max(1, vals.length)), hist,
      mean: vals.reduce((a, h) => a + h[5]! * h[3], 0) / w,
      top: [...vals].sort((a, b) => b[5]! - a[5]!).slice(0, 8),
      area: layer?.size_m ? vals.length * (Math.sqrt(3) / 2) * layer.size_m ** 2 : null,
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hexes, d0, d1]);

  // the frame with the honeycomb on it (density colours, busier = more solid)
  useEffect(() => {
    const c = cv.current;
    if (!c || !head || !ep) return;
    const img = new Image();
    img.onload = () => {
      const W = img.naturalWidth, H = img.naturalHeight;
      c.width = W; c.height = H;
      const ctx = c.getContext("2d")!;
      ctx.drawImage(img, 0, 0);
      const k = W / (head.cols * head.cell_px) * (head.cols * head.cell_px) / W;   // image is the video frame size
      void k;
      hexes.forEach((h, i) => {
        if (h[5] == null) return;
        const r = h[2];
        const sx = W / (head.cols * head.cell_px), sy = sx;
        ctx.beginPath();
        for (let j = 0; j < r.length; j += 2) (j ? ctx.lineTo(r[j] * sx, r[j + 1] * sy) : ctx.moveTo(r[j] * sx, r[j + 1] * sy));
        ctx.closePath();
        const col = HEAT_RGB[band(h[5])];
        ctx.fillStyle = `rgba(${col.join(",")},${i === hi ? 0.85 : CELL_FILL[band(h[5])] + CELL_LEVEL_STEP * hexLevel(h[3], layer!.vol_p90) + 0.08})`;
        ctx.fill();
        ctx.strokeStyle = i === hi ? "#fff" : `rgba(${cellEdgeRgb(col).join(",")},${CELL_EDGE[band(h[5])]})`;
        ctx.lineWidth = i === hi ? 4 : 1.5;
        ctx.stroke();
      });
    };
    img.src = withKey(`/api/cameras/${cam}/snapshot?t=${((ep.t_start + (ep.t_end ?? ep.t_start + 20)) / 2).toFixed(1)}`);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [head, ep, hi, cam]);

  if (head === undefined) return null;
  if (head === null || !hexes.length)
    return (
      <div className="card mt">
        <h2>Density heatmap</h2>
        <div className="empty">No density heatmap for this video yet — open the Run view and press “Prepare flow and density for this video”.</div>
      </div>
    );

  const shareOpt: EChartsOption = {
    tooltip: { trigger: "item", formatter: (p: any) => `${p.name}: ${(p.value * 100).toFixed(0)} % of the road seen` },
    grid: { left: 90, right: 30, top: 10, bottom: 30 },
    xAxis: { ...xAxisVal("share of the road"), max: 1, axisLabel: { color: T.muted, formatter: (v: number) => `${Math.round(v * 100)} %` } },
    yAxis: yAxisCat([...BAND].reverse()),
    series: [{ type: "bar", data: [2, 1, 0].map((b) => ({ value: stats.share[b], itemStyle: { color: HEAT_HEX[b] } })), barWidth: 22,
      label: { show: true, position: "right", color: T.text2, formatter: (p: any) => `${Math.round(p.value * 100)} %` } }],
  };
  const histOpt: EChartsOption = {
    tooltip: { trigger: "axis" },
    grid: { left: 46, right: 14, top: 26, bottom: 40 },
    xAxis: xAxisCat(stats.hist.map((_, i) => `${i * 5}${i === 11 ? "+" : `–${i * 5 + 5}`}`), "% of the time occupied"),
    yAxis: yAxisVal("road spots"),
    series: [{ type: "bar", data: stats.hist.map((n, i) => ({ value: n, itemStyle: { color: HEAT_HEX[band((i * 5 + 2.5) / 100)] } })) }],
  };

  return (
    <div className="card mt">
      <div className="row" style={{ marginBottom: 10 }}>
        <h2 style={{ margin: 0, flex: 1 }}>Density heatmap <span className="sub">(found automatically from all vehicles)</span></h2>
        {head.epochs.filter((e) => (e.cells ?? e.hex)?.hexes.length).length > 1 && (
          <select value={epoch} onChange={(e) => setEpoch(+e.target.value)}>
            {head.epochs.filter((e) => (e.cells ?? e.hex)?.hexes.length).map((e) => (
              <option key={e.id} value={e.id}>View {e.id + 1}: {fmt(e.t_start)}–{e.t_end != null ? fmt(e.t_end) : "end"} s</option>
            ))}
          </select>
        )}
      </div>
      <div className="grid g4">
        <Tile label="Road seen" value={stats.area != null ? Math.round(stats.area) : stats.n} unit={stats.area != null ? "m²" : "spots"} note={`${stats.n} cells of ${layer?.size_m ?? "?"} m`} />
        <Tile label="Average occupancy" value={pct(stats.mean)} note="share of the time vehicles stood on the road (vehicle-weighted)" />
        <Tile label="Heavy spots" value={pct(stats.share[2])} note={`of the road ≥ ${Math.round(d1 * 100)} % occupied`} />
        <Tile label="Light spots" value={pct(stats.share[0])} note={`of the road < ${Math.round(d0 * 100)} % occupied`} />
      </div>
      <div className="grid g2 mt" style={{ alignItems: "start" }}>
        <div>
          <canvas ref={cv} style={{ width: "100%", borderRadius: 8, display: "block", background: "#000" }} />
          <div className="sub" style={{ marginTop: 6 }}>
            Green &lt; {Math.round(d0 * 100)} % · yellow {Math.round(d0 * 100)}–{Math.round(d1 * 100)} % · red ≥ {Math.round(d1 * 100)} % of the time occupied.
            Busier hexagons are more solid. The same map is on the Flight map.
          </div>
        </div>
        <div>
          <h3>How much of the road is light / moderate / heavy</h3>
          <Chart option={shareOpt} height={150} />
          <h3 className="mt">Occupancy across the road</h3>
          <Chart option={histOpt} height={220} />
        </div>
      </div>
      <h3 className="mt">Busiest spots</h3>
      <table>
        <thead><tr><th>#</th><th className="num">Occupied</th><th>Density</th><th className="num">Vehicles over it</th><th className="sub">hover a row to find it in the picture</th></tr></thead>
        <tbody>{stats.top.map((h, i) => {
          const b = band(h[5]!);
          return (
            <tr key={i} onMouseEnter={() => setHi(hexes.indexOf(h))} onMouseLeave={() => setHi(null)}>
              <td>{i + 1}</td><td className="num">{pct(h[5])}</td>
              <td><span className="badge" style={{ borderColor: HEAT_HEX[b], color: HEAT_HEX[b] }}>{BAND[b]}</span></td>
              <td className="num">≈ {h[3]}</td><td />
            </tr>
          );
        })}</tbody>
      </table>
    </div>
  );
}

// ------------------------------------------------------------------ drawn lanes
export function LaneAnalytics({ cam }: { cam: string }) {
  const [d, setD] = useState<LanesData | null | undefined>(undefined);
  useEffect(() => {
    api<LanesData>(`/api/cameras/${cam}/overlay/lanes`).then((x) => setD(x && x.lanes?.length ? x : null)).catch(() => setD(null));
  }, [cam]);
  if (d === undefined) return null;
  if (d === null)
    return (
      <div className="card mt">
        <h2>Lanes</h2>
        <div className="empty">
          No lanes yet. Open <Link to={`/cameras/${cam}/setup`}>Setup → Lanes</Link> and press <b>✨ Detect lanes automatically</b>,
          then Save: counts, busyness and movements between lanes appear here within seconds — no re-processing.
        </div>
      </div>
    );

  const [b0, b1] = d.bands;
  const lanes = d.lanes;
  const names = lanes.map((l) => l.name);
  const classes = sortClasses([...new Set(lanes.flatMap((l) => Object.keys(l.summary.by_class)))]);
  const total = lanes.reduce((a, l) => a + l.summary.vehicles, 0);
  const busiest = [...lanes].sort((a, b) => b.summary.mean_occ - a.summary.mean_occ)[0];

  const volOpt: EChartsOption = {
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
    legend: { data: classes },
    grid: { left: 130, right: 24, top: 36, bottom: 30 },
    xAxis: xAxisVal("vehicles"),
    yAxis: yAxisCat([...names].reverse()),
    series: classes.map((c) => ({ name: c, type: "bar", stack: "v", itemStyle: { color: classColor(c) },
      data: [...lanes].reverse().map((l) => l.summary.by_class[c] ?? 0) })),
  };
  const t = d.series.t;
  const occOpt: EChartsOption = {
    tooltip: { trigger: "axis", valueFormatter: (v: any) => (v == null ? "–" : `${Math.round(v * 100)} %`) },
    legend: { data: names },
    grid: { left: 52, right: 78, top: 40, bottom: 40 },
    xAxis: { ...xAxisCat(t.map((s) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`), "video time") },
    yAxis: { ...yAxisVal("lane covered"), axisLabel: { color: T.muted, formatter: (v: number) => `${Math.round(v * 100)} %` } },
    series: lanes.map((l, i) => ({
      name: l.name, type: "line", smooth: true, showSymbol: false, data: d.series[l.id].occ, itemStyle: { color: l.color },
      lineStyle: { width: 2 },
      ...(i === 0 ? { markLine: { silent: true, symbol: "none", label: { color: T.muted, formatter: (p: any) => p.name },
        data: [{ name: "moderate", yAxis: b0, lineStyle: { color: HEAT_HEX[1], type: "dashed" } },
               { name: "heavy", yAxis: b1, lineStyle: { color: HEAT_HEX[2], type: "dashed" } }] } } : {}),
    })),
  };
  const nowOpt: EChartsOption = {
    tooltip: { trigger: "axis" },
    legend: { data: names },
    grid: { left: 46, right: 20, top: 40, bottom: 40 },
    xAxis: xAxisCat(t.map((s) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`), "video time"),
    yAxis: yAxisVal("vehicles in the lane"),
    series: lanes.map((l) => ({ name: l.name, type: "line", smooth: true, showSymbol: false, data: d.series[l.id].now,
      itemStyle: { color: l.color } })),
  };
  const bandOpt: EChartsOption = {
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: any) => `${Math.round(v * 100)} % of the time` },
    legend: { data: BAND },
    grid: { left: 130, right: 24, top: 36, bottom: 30 },
    xAxis: { ...xAxisVal("share of the time"), max: 1, axisLabel: { color: T.muted, formatter: (v: number) => `${Math.round(v * 100)} %` } },
    yAxis: yAxisCat([...names].reverse()),
    series: BAND.map((b, k) => ({ name: b, type: "bar", stack: "b", itemStyle: { color: HEAT_HEX[k] },
      data: [...lanes].reverse().map((l) => l.summary.band_share[k]) })),
  };
  const byId = Object.fromEntries(lanes.map((l) => [l.id, l]));
  // "from" lanes on the left, "to" lanes on the right: a Sankey must have no cycles, and A → B
  // together with B → A (U-turns, weaving) is normal traffic
  const moves = d.transitions.filter(([a, b]) => a !== b);
  const laneName = (key: string) => { const id = key.slice(key.indexOf(":") + 1); return byId[id]?.name ?? id; };
  const sankeyOpt: EChartsOption = {
    tooltip: { trigger: "item", formatter: (p: any) => (p.dataType === "edge"
      ? `${laneName(p.data.source)} → ${laneName(p.data.target)}: ${p.data.value} vehicles` : laneName(p.name)) },
    series: [{
      type: "sankey", left: 110, right: 110, top: 10, bottom: 10, nodeGap: 14, emphasis: { focus: "adjacency" },
      label: { color: T.text, fontSize: 12, formatter: (p: any) => laneName(p.name) }, lineStyle: { color: "gradient", opacity: 0.45 },
      data: [...new Set(moves.map(([a]) => `from:${a}`)), ...new Set(moves.map(([, b]) => `to:${b}`))].map((k) => ({
        name: k, itemStyle: { color: byId[k.slice(k.indexOf(":") + 1)]?.color },
        label: { position: k.startsWith("from:") ? "left" : "right" } })),
      links: moves.map(([a, b, n]) => ({ source: `from:${a}`, target: `to:${b}`, value: n })),
    }] as any,
  };

  return (
    <div className="card mt">
      <div className="row" style={{ marginBottom: 10 }}>
        <h2 style={{ margin: 0, flex: 1 }}>Lanes <span className="sub">— each in its own colour, as in the player's Flow view</span></h2>
        <Link className="btn small" to={`/cameras/${cam}/setup`}>Edit lanes</Link>
      </div>
      <div className="grid g4">
        <Tile label="Lanes" value={lanes.length} note={lanes.map((l) => l.name).join(" · ")} />
        <Tile label="Vehicles in lanes" value={total} note="a vehicle that used two lanes counts in both" />
        <Tile label="Busiest lane" value={busiest?.name ?? "–"} note={busiest ? `${pct(busiest.summary.mean_occ)} covered on average` : undefined} />
        <Tile label="Lane changes / merges" value={d.transitions.reduce((a, x) => a + x[2], 0)} note="vehicles moving from one drawn lane to another" />
      </div>
      <table className="mt">
        <thead><tr><th>Lane</th><th className="num">Vehicles</th><th>Types</th><th className="num">Avg speed</th>
          <th className="num">Avg density</th><th className="num">Peak density</th><th>Time light / moderate / heavy</th><th className="num">Time to cross</th></tr></thead>
        <tbody>{lanes.map((l) => (
          <tr key={l.id}>
            <td><span className="swatch" style={{ background: l.color }} /><b>{l.name}</b></td>
            <td className="num">{l.summary.vehicles}</td>
            <td className="sub">{Object.entries(l.summary.by_class).slice(0, 3).map(([c, n]) => `${c.replace("_", " ")} ${n}`).join(" · ")}</td>
            <td className="num">{l.summary.mean_kmh != null ? `${fmt(l.summary.mean_kmh)} km/h` : "–"}</td>
            <td className="num">{pct(l.summary.mean_occ)}</td>
            <td className="num">{pct(l.summary.peak_occ)}</td>
            <td>
              <div style={{ display: "flex", height: 10, borderRadius: 5, overflow: "hidden", minWidth: 120 }}>
                {l.summary.band_share.map((s, k) => <div key={k} title={`${BAND[k]} ${pct(s)}`} style={{ width: `${s * 100}%`, background: HEAT_HEX[k] }} />)}
              </div>
            </td>
            <td className="num">{l.summary.mean_travel_s != null ? `${fmt(l.summary.mean_travel_s, 1)} s` : "–"}</td>
          </tr>
        ))}</tbody>
      </table>
      <div className="sub" style={{ marginTop: 6 }}>
        Density = share of the lane covered by vehicles: light &lt; {Math.round(b0 * 100)} %, moderate &lt; {Math.round(b1 * 100)} %, heavy above.
        Time to cross = average for vehicles that drove most of the lane.
      </div>
      <div className="grid g2 mt">
        <div><h3>Vehicles per lane</h3><Chart option={volOpt} height={Math.max(160, lanes.length * 40 + 70)} /></div>
        <div><h3>Time spent light / moderate / heavy</h3><Chart option={bandOpt} height={Math.max(160, lanes.length * 40 + 70)} /></div>
      </div>
      <h3 className="mt">Lane density over time</h3>
      <Chart option={occOpt} height={280} />
      <h3 className="mt">Vehicles in each lane over time</h3>
      <Chart option={nowOpt} height={240} />
      <h3 className="mt">Movements between lanes (merges, diversions, U-turns)</h3>
      {moves.length ? <Chart option={sankeyOpt} height={Math.max(200, lanes.length * 50)} />
        : <div className="sub">No vehicle moved from one drawn lane into another.</div>}
    </div>
  );
}
