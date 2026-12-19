import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  ArrowRight,
  ChartNoAxesCombined,
  Check,
  ChevronDown,
  CircleHelp,
  Cpu,
  History,
  LayoutDashboard,
  MapPin,
  Pause,
  PersonStanding,
  Play,
  Radar,
  Radio,
  RadioTower,
  RefreshCw,
  RotateCcw,
  Scan,
  SkipBack,
  SkipForward,
  UserRound,
  X,
} from "lucide-react";
import "@fontsource-variable/manrope";
import "./style.css";
import { Room } from "./Room";
import { Performance, Signal } from "./Charts";
import {
  get,
  pct,
  value,
  tasks,
  taskName,
  type Frame,
  type Health,
  type Sample,
  type Report,
} from "./data";

function Shell() {
  const [monitor, setMonitor] = useState(true);
  const [data, setData] = useState<{
    health: Health;
    samples: Sample[];
    report: Report;
  }>();
  const [error, setError] = useState("");
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    Promise.all([
      get<Health>("health"),
      get<Sample[]>("samples"),
      get<Report>("metrics"),
    ])
      .then(([health, samples, report]) => setData({ health, samples, report }))
      .catch((e) => setError(e.message));
  }, []);
  return (
    <>
      <header>
        <div className="wrap top">
          <div className="brand">
            <Radar size={32} strokeWidth={2.2} />
            <span>WiSense</span>
          </div>
          <nav>
            <button
              className={monitor ? "active" : ""}
              onClick={() => setMonitor(true)}
            >
              <LayoutDashboard />
              İzleme
            </button>
            <button
              className={!monitor ? "active" : ""}
              onClick={() => setMonitor(false)}
            >
              <ChartNoAxesCombined />
              Model performansı
            </button>
          </nav>
          <div className="status">
            <span className={data ? "dot" : "muted dot"} />
            {data ? "API bağlı" : error ? "Bağlantı yok" : "Bağlanıyor"}
            <button
              title="Sistem bilgisi"
              onClick={() => dialog.current?.showModal()}
            >
              <CircleHelp />
            </button>
          </div>
        </div>
      </header>
      <main className="wrap">
        {error ? (
          <section className="panel blank">
            {error}
            <button onClick={() => location.reload()}>
              <RefreshCw />
              Tekrar dene
            </button>
          </section>
        ) : !data ? (
          <p>Kayıtlar okunuyor…</p>
        ) : (
          <>
            <div className="intro">
              <div>
                <p className="eyebrow">
                  WiMANS <b>/</b> {monitor ? "KAYIT OYNATICI" : "DEĞERLENDİRME"}
                </p>
                <h1>{monitor ? "Sınıf izleme" : "Model performansı"}</h1>
              </div>
              <div className="env">
                <span>
                  <Radio />
                  {data.health.band.replace(".", ",")} GHz
                </span>
                <span>
                  <Cpu />
                  {data.health.model ?? "Etiket önizlemesi"}
                </span>
              </div>
            </div>
            <div hidden={!monitor}>
              {data.samples.length ? (
                <Dashboard visible={monitor} samples={data.samples} />
              ) : (
                <section className="panel blank">
                  Test kayıtları bulunamadı. Veri hazırlama adımını çalıştırın
                  veya model paketini yükleyin.
                </section>
              )}
            </div>
            {!monitor && <Performance report={data.report} />}
          </>
        )}
      </main>
      <dialog ref={dialog}>
        <button
          className="close"
          aria-label="Kapat"
          onClick={() => dialog.current?.close()}
        >
          <X />
        </button>
        <h2>
          <Radar />
          WiSense
        </h2>
        <p>
          WiMANS veri setinin sınıf kayıtlarını üçer saniyelik kesitler halinde
          oynatır. Telefonun veya bilgisayarın Wi-Fi sinyalini okumaz.
        </p>
        <p>
          Simülasyonda A–E etiketleri yaklaşık bölgeyi gösterir. Kroki ölçekli
          değildir. Bölgelerden birine dokunarak ilgili gerçek etikete sahip
          kayda geçebilirsin.
        </p>
        <p>
          {data?.health.model
            ? "Her tahmin kaydın tamamından hesaplanır. Yüzdeler seçilen sınıfın model skorlarıdır."
            : "Önizleme, yalnızca veri setinin etiketlerini gösterir. Colab modeli yüklendiğinde tahminler açılır."}
        </p>
        <a
          href="https://github.com/huangshk/WiMANS"
          target="_blank"
          rel="noreferrer"
        >
          WiMANS veri seti ↗
        </a>
      </dialog>
    </>
  );
}

function Dashboard({
  samples,
  visible,
}: {
  samples: Sample[];
  visible: boolean;
}) {
  const [index, setIndex] = useState(0),
    [run, setRun] = useState(false);
  const [frame, setFrame] = useState<Frame>(),
    [elapsed, setElapsed] = useState(0);
  const [past, setPast] = useState<Frame[]>([]),
    [error, setError] = useState("");
  const [version, setVersion] = useState(0);
  const offset = useRef(0);
  useEffect(() => {
    if (!visible) setRun(false);
  }, [visible]);
  function select(i: number) {
    offset.current = 0;
    setElapsed(0);
    setError("");
    setIndex((i + samples.length) % samples.length);
    setVersion((v) => v + 1);
  }
  useEffect(() => {
    let canceled = false;
    get<Frame>("replay/" + samples[index].id)
      .then((f) => {
        if (canceled) return;
        setFrame(f);
        setPast((list) =>
          [f, ...list.filter((item) => item.id !== f.id)].slice(0, 5),
        );
      })
      .catch((e) => {
        if (!canceled) {
          setError(e.message);
          setRun(false);
        }
      });
    return () => {
      canceled = true;
    };
  }, [index, version, samples]);
  const current = frame?.id === samples[index].id;
  useEffect(() => {
    if (!run || !frame || !current) return;
    const start = performance.now() - offset.current;
    const timer = setInterval(() => {
      offset.current = performance.now() - start;
      if (offset.current >= frame.duration_ms) {
        clearInterval(timer);
        if (index + 1 < samples.length) select(index + 1);
        else {
          setRun(false);
          offset.current = frame.duration_ms;
          setElapsed(frame.duration_ms);
        }
      } else setElapsed(offset.current);
    }, 40);
    return () => clearInterval(timer);
  }, [run, frame, index, current, version]);
  if (error)
    return (
      <section className="panel blank">
        {error}
        <button onClick={() => select(index)}>
          <RefreshCw />
          Yeniden dene
        </button>
      </section>
    );
  if (!frame) return <p>Sinyal yükleniyor…</p>;
  const display = frame.prediction ?? frame.truth;
  const isModel = !!frame.prediction,
    progress = elapsed / frame.duration_ms;
  const controls = [
    {
      name: "Kaydı başa sar",
      icon: <RotateCcw />,
      action: () => select(index),
    },
    {
      name: "Önceki kayıt",
      icon: <SkipBack />,
      action: () => select(index - 1),
    },
    {
      name: run ? "Duraklat" : "Oynat",
      icon: run ? <Pause /> : <Play />,
      action: () => {
        if (progress >= 1) select(0);
        setRun(!run);
      },
    },
    {
      name: "Sonraki kayıt",
      icon: <SkipForward />,
      action: () => select(index + 1),
    },
  ];
  function zone(s: string) {
    const i = samples.findIndex((a, i) => a.truth.location === s && i > index);
    setRun(false);
    select(i < 0 ? samples.findIndex((a) => a.truth.location === s) : i);
  }
  return (
    <div className="grid" aria-busy={!current}>
      <section className="panel map">
        <h2>
          <Scan />
          Konum krokisi <small className="chip">WiMANS simülasyonu</small>
        </h2>
        <div className="blueprint">
          <Room location={display.location} onZone={zone} />
          <div className="key">
            <span>
              <UserRound />
              {isModel ? "Model tahmini" : "Gerçek etiket"}
            </span>
            <span>
              <RadioTower />
              Verici / Alıcı
            </span>
          </div>
        </div>
        <div className="player">
          <label className="choose">
            <span>
              Test kaydı{" "}
              {frame.wifi_band &&
                "· " + frame.wifi_band.replace(".", ",") + " GHz"}
            </span>
            <strong>{frame.id}</strong>
            <ChevronDown />
            <select
              value={index}
              aria-label="Test kaydı"
              onChange={(e) => {
                setRun(false);
                select(+e.target.value);
              }}
            >
              {samples.map((s, i) => (
                <option key={s.id} value={i}>
                  {i + 1}. {s.id}{" "}
                  {s.wifi_band && s.wifi_band.replace(".", ",") + " GHz"} ·{" "}
                  {s.truth.location
                    ? s.truth.location + " / " + value(s.truth, "activity")
                    : "Oda boş"}
                </option>
              ))}
            </select>
          </label>
          <div className="buttons">
            {controls.map((c, i) => (
              <button
                key={i}
                className={i === 2 ? "play" : ""}
                onClick={c.action}
                title={c.name}
                aria-label={c.name}
              >
                {c.icon}
              </button>
            ))}
          </div>
          <div className="time">
            <span>
              {(elapsed / 1000).toFixed(1).replace(".", ",")} / 3,0 sn
            </span>
            <div>
              <i style={{ width: progress * 100 + "%" }} />
            </div>
          </div>
        </div>
      </section>
      <section className="panel results">
        <h2>
          <Cpu />
          {isModel ? "Model tahmini" : "Gerçek etiket"}
          <small>
            {index + 1} / {samples.length}
          </small>
        </h2>
        <div className="readouts">
          {tasks.map((key, i) => {
            const Icon = [UserRound, MapPin, PersonStanding][i];
            return (
              <div className="reading" key={key}>
                <span className={"glyph " + key}>
                  <Icon />
                </span>
                <div>
                  <span>{taskName[key]}</span>
                  <strong>{value(display, key)}</strong>
                </div>
                {isModel && <b>{pct(frame.prediction?.scores[key])}</b>}
              </div>
            );
          })}
        </div>
        <div className="compare">
          {isModel ? (
            <>
              <h3>Gerçek etiketle karşılaştırma</h3>
              {tasks.map((key) => (
                <div className="match" key={key}>
                  <span>{taskName[key]}</span>
                  <b>{value(frame.truth, key)}</b>
                  {frame.truth[key] == null && display[key] == null ? (
                    "—"
                  ) : frame.truth[key] === display[key] ? (
                    <Check />
                  ) : (
                    <X color="#ff9b83" />
                  )}
                </div>
              ))}
            </>
          ) : (
            <>
              <h3>
                <Activity />
                Sinyal önizlemesi
              </h3>
              <p>
                {display.presence
                  ? "Kroki veri setindeki gerçek konumu gösteriyor."
                  : "Bu kayıtta sınıf boş. Konum ve aktivite etiketi yok."}{" "}
                Tahminler ve olasılıklar Colab modeli yüklendiğinde açılır.
              </p>
            </>
          )}
        </div>
      </section>
      <Signal frame={frame} progress={progress} />
      <section className="panel history">
        <h2>
          <History />
          Aktivite geçmişi
        </h2>
        <div>
          {past.map((f) => {
            const item = f.prediction ?? f.truth;
            return (
              <button
                key={f.id}
                onClick={() => {
                  setRun(false);
                  select(samples.findIndex((s) => s.id === f.id));
                }}
              >
                <span className={"dot " + (item.presence ? "" : "muted")} />
                <b>{item.presence ? value(item, "activity") : "Oda boş"}</b>
                <span>{item.location ? "Bölge " + item.location : "—"}</span>
                <code>{f.id}</code>
                <ArrowRight />
              </button>
            );
          })}
        </div>
        {past.length === 1 && (
          <p className="note">Oynattığın son beş kayıt burada listelenir.</p>
        )}
      </section>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<Shell />);
