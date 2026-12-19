import { useState } from "react";
import {
  Activity,
  Award,
  ChartNoAxesCombined,
  PackageOpen,
} from "lucide-react";
import {
  pct,
  tasks,
  taskName,
  title,
  type Task,
  type Frame,
  type Report,
} from "./data";

const colors = ["#43e6c3", "#79aaff", "#c39aff"];
function Lines({
  series,
  labels,
  progress,
  prefix,
  unit,
}: {
  series: number[][];
  labels: string[];
  progress?: number;
  prefix: string;
  unit: string;
}) {
  const [cursor, setCursor] = useState<number | null>(null);
  const n = series[0].length;
  const lo = Math.min(...series.flat()),
    hi = Math.max(...series.flat()),
    pad = Math.max(0.005, (hi - lo) * 0.08);
  const min = lo - pad,
    max = hi + pad;
  const X = (i: number) => (n === 1 ? 316 : 48 + (548 * i) / (n - 1));
  const Y = (v: number) => 12 + (105 * (max - v)) / (max - min);
  const tick = (i: number) =>
    unit === "s"
      ? (i * 3).toFixed(1) + " s"
      : String(1 + Math.round(i * (n - 1)));
  return (
    <div className="chart">
      <div className="legend">
        {labels.map((name, j) => (
          <span key={name}>
            <i style={{ background: colors[j] }} />
            {name} {cursor != null && series[j][cursor].toFixed(3)}
          </span>
        ))}
      </div>
      <svg
        role="img"
        aria-label={prefix}
        viewBox="0 0 620 149"
        onPointerLeave={() => setCursor(null)}
        onPointerMove={(e) => {
          const b = e.currentTarget.getBoundingClientRect();
          setCursor(
            Math.round(
              Math.max(
                0,
                Math.min(
                  1,
                  (((e.clientX - b.left) * 620) / b.width - 48) / 548,
                ),
              ) *
                (n - 1),
            ),
          );
        }}
      >
        {[0, 0.3333, 0.6667, 1].map((t, i) => (
          <g key={i}>
            <path
              d={`M48 ${12 + 105 * t}h548`}
              stroke="#293744"
              strokeDasharray="3 4"
            />
            <text x="36" y={16 + 105 * t} textAnchor="end">
              {(max - t * (max - min)).toFixed(2)}
            </text>
          </g>
        ))}
        {Array.from(
          { length: Math.min(n, 7) },
          (_, i) => i / Math.max(1, Math.min(n, 7) - 1),
        ).map((t) => (
          <text
            key={t}
            x={n === 1 ? 316 : 48 + 548 * t}
            y="141"
            textAnchor="middle"
          >
            {tick(t)}
          </text>
        ))}
        {series.map((line, j) =>
          n > 1 ? (
            <polyline
              key={j}
              stroke={colors[j]}
              fill="none"
              strokeWidth="1.8"
              strokeLinejoin="round"
              points={line.map((v, i) => X(i) + "," + Y(v)).join(" ")}
            />
          ) : (
            <circle key={j} cx={316} cy={Y(line[0])} r={4} fill={colors[j]} />
          ),
        )}
        {progress != null && progress > 0 && (
          <path
            d={`M${48 + 548 * progress} 6v116`}
            stroke="white"
            strokeWidth="1.5"
          />
        )}
        {cursor != null && (
          <g>
            <path
              d={`M${X(cursor)} 6v116`}
              stroke="#b8c7d3"
              strokeDasharray="3 3"
            />
            {series.map((line, j) => (
              <circle
                key={j}
                cx={X(cursor)}
                cy={Y(line[cursor])}
                r={4}
                fill={colors[j]}
              />
            ))}
          </g>
        )}
      </svg>
    </div>
  );
}

export function Signal({
  frame,
  progress,
}: {
  frame: Frame;
  progress: number;
}) {
  return (
    <section className="panel signal">
      <h2>
        <Activity />
        CSI sinyali<small>3,0 sn</small>
      </h2>
      <Lines
        series={frame.signal}
        labels={frame.channels.map((v) => "Kanal " + v)}
        progress={progress}
        prefix="CSI genlikleri"
        unit="s"
      />
      <p className="note">30 ms aralıklarla ortalama log(1 + genlik)</p>
    </section>
  );
}

export function Performance({ report }: { report: Report }) {
  const [key, setKey] = useState<Task>("activity"),
    [name, setName] = useState(report.best ?? "");
  const [band, setBand] = useState("both");
  if (!report.best)
    return (
      <section className="panel blank">
        <PackageOpen size={36} />
        <h2>Model paketi bekleniyor</h2>
        <p>
          Üç modelin test metrikleri, hata matrisleri ve eğitim eğrileri Colab
          çıktısı yüklendiğinde burada görünecek.
        </p>
        <code>WiSense_export.zip</code>
      </section>
    );
  const models = report.deployment
    ? { [report.best]: report.deployment, ...report.models }
    : report.models;
  const entry = models[name],
    score = (entry.by_band?.[band] ?? entry.test)[key],
    top = Math.max(1, ...score.matrix.flat());
  return (
    <div className="performance">
      <section className="panel">
        <h2>
          <ChartNoAxesCombined />
          Test sonuçları <small>{score.n} kayıt</small>
        </h2>
        <div className="tabs">
          {tasks.map((k) => (
            <button
              key={k}
              onClick={() => setKey(k)}
              className={key === k ? "active" : ""}
            >
              {taskName[k]}
            </button>
          ))}
        </div>
        <div className="scroll">
          {report.deployment && (
            <div className="tabs">
              {["both", "2.4", "5"].map((b) => (
                <button
                  key={b}
                  className={band === b ? "active" : ""}
                  onClick={() => setBand(b)}
                >
                  {b === "both" ? "İki bant" : b.replace(".", ",") + " GHz"}
                </button>
              ))}
            </div>
          )}
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Accuracy</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>Makro F1</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(models).map(([k, m]) => (
                <tr
                  key={k}
                  className={name === k ? "current" : ""}
                  onClick={() => setName(k)}
                >
                  <td>
                    <button onClick={() => setName(k)}>
                      {k}
                      {k === report.best && <Award size={17} />}
                    </button>
                  </td>
                  {(
                    ["accuracy", "precision", "recall", "macro_f1"] as const
                  ).map((metric) => (
                    <td key={metric}>
                      {pct((m.by_band?.[band] ?? m.test)[key][metric])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="note">
          Precision ve recall makro ortalamadır. Konum ve aktivite yalnız gerçek
          tek kişili kayıtlarda ölçülür. <br />
          {report.deployment
            ? "WiSenseV3 · " +
              taskName[key] +
              " · " +
              ((
                {
                  classwise: "Sınıf bazlı ağırlıklar",
                  mean: "Olasılık ortalaması",
                } as Record<string, string>
              )[report.deployment.selection[key].selected] ??
                report.deployment.selection[key].selected)
            : "Seçilen model · " + report.best}
        </p>
      </section>
      <div className="report-grid">
        <section className="panel">
          <h2>Hata matrisi</h2>
          <p>
            {name} · {taskName[key]}
          </p>
          <div className="scroll">
            <table className="matrix">
              <thead>
                <tr>
                  <th>Gerçek ↓ / Tahmin →</th>
                  {score.labels.map((l, i) => (
                    <th title={title(l)} key={l}>
                      {i + 1}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {score.matrix.map((row, i) => (
                  <tr key={i}>
                    <th>
                      {i + 1} · {title(score.labels[i])}
                    </th>
                    {row.map((v, j) => (
                      <td
                        key={j}
                        style={{
                          background: `rgba(49,226,192,${0.04 + (0.6 * v) / top})`,
                        }}
                      >
                        {v}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
        <section className="panel">
          <h2>Eğitim eğrileri</h2>
          {entry.history.length === 0 ? (
            <p>Eğitim eğrileri için tablodan tek bir ağ seçin.</p>
          ) : (
            <>
              <p>
                {name} · Seçilen epoch {entry.epoch}
              </p>
              {["loss", "acc"].map((k) => (
                <div key={k}>
                  <h3>
                    {taskName[key]} · {k === "loss" ? "Kayıp" : "Doğruluk"}
                  </h3>
                  <Lines
                    prefix={k}
                    unit="epoch"
                    labels={["Eğitim", "Doğrulama"]}
                    series={["", "val_"].map((p) =>
                      entry.history.map((h) => h[p + key + "_" + k]),
                    )}
                  />
                </div>
              ))}
            </>
          )}
        </section>
      </div>
    </div>
  );
}
