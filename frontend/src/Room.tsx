import { UserRound, Wifi, RadioTower } from "lucide-react";

const zones = [
  ["A", 184, 98],
  ["B", 466, 98],
  ["C", 325, 158],
  ["D", 184, 219],
  ["E", 466, 219],
] as const;

function Desk({ x, y, r = 0 }: { x: number; y: number; r?: number }) {
  return (
    <g
      transform={`translate(${x} ${y}) rotate(${r})`}
      stroke="#536679"
      strokeWidth="1.2"
      fill="#1b3041"
    >
      {[-20, 20].map((dx) => (
        <g key={dx} transform={`translate(${dx} 14)`}>
          <rect x="-11" width="22" height="17" rx="5" />
          <rect x="-11" y="14" width="22" height="4" rx="2" fill="#34475b" />
        </g>
      ))}
      <rect x="-40" y="-13" width="80" height="30" rx="3" />
      <path d="M-37 13H37 M0 13V-10" stroke="#354c61" />
      <g transform="rotate(-12 -20 0)">
        <rect x="-28" y="-8" width="12" height="16" rx="1" fill="#32475c" />
        <path d="M-25 -4h6m-6 3h6m-6 3h4" strokeWidth="0.8" />
      </g>
    </g>
  );
}
function Plant({ x, y }: { x: number; y: number }) {
  return (
    <g transform={`translate(${x} ${y})`} stroke="#416359" fill="#203f3e">
      <circle r="12" />
      {[0, 55, 105, 160, 210, 270, 315].map((r) => (
        <path
          key={r}
          d="M0 0 Q-9 -9 0 -17 Q8 -12 0 0"
          transform={`rotate(${r})`}
        />
      ))}
    </g>
  );
}

export function Room({
  location,
  onZone,
}: {
  location?: string | null;
  onZone: (s: string) => void;
}) {
  return (
    <svg
      className="room"
      viewBox="0 0 650 320"
      role="group"
      aria-label="Sınıf simülasyonu. Bir bölge seçerek ilgili test kaydını açın."
    >
      <defs>
        <pattern id="grid" width="19" height="19" patternUnits="userSpaceOnUse">
          <path d="M19 0H0V19" stroke="#2b4257" fill="none" opacity=".46" />
        </pattern>
        <radialGradient id="aura">
          <stop stopColor="#36efcf" stopOpacity=".36" />
          <stop offset="1" stopColor="#20e3c0" stopOpacity="0" />
        </radialGradient>
        <linearGradient id="wire">
          <stop stopColor="#69abff" />
          <stop offset=".5" stopColor="#33efd0" stopOpacity=".2" />
          <stop offset="1" stopColor="#69abff" />
        </linearGradient>
      </defs>
      <rect x="48" y="19" width="554" height="277" rx="3" fill="#112130" />
      <rect x="48" y="19" width="554" height="277" fill="url(#grid)" />
      <g fill="none" stroke="#748699" strokeWidth="6">
        <path d="M119 296H48V19H602V296H176" />
      </g>
      <path
        d="M119 298V240A57 57 0 0 1 176 297"
        fill="none"
        stroke="#728498"
        strokeWidth="1.6"
      />
      {[110, 438].map((x) => (
        <g key={x} transform={`translate(${x} 19)`}>
          <rect y="-4" height="8" width="102" fill="#102437" stroke="#7593ae" />
          <path d="M0 0h102M51 -4v8" stroke="#7593ae" />
        </g>
      ))}
      <rect
        x="246"
        y="22"
        width="158"
        height="8"
        rx="1"
        fill="#264551"
        stroke="#668894"
      />
      <g fill="none" stroke="url(#wire)" strokeDasharray="4 6" opacity=".8">
        <path d="M48 158Q325 15 602 158Q325 301 48 158H602" />
        <path d="M48 158Q325 -57 602 158Q325 373 48 158" opacity=".5" />
      </g>
      <Desk x={82} y={90} r={-90} />
      <Desk x={82} y={227} r={-90} />
      <Desk x={568} y={90} r={90} />
      <Desk x={568} y={227} r={90} />
      <Desk x={268} y={248} />
      <Desk x={382} y={248} />
      <Desk x={325} y={78} r={180} />
      <Plant x={75} y={272} />
      <Plant x={572} y={271} />
      {[48, 602].map((x, i) => (
        <g key={x} transform={`translate(${x} 158)`} color="#8cbaff">
          <rect
            x="-16"
            y="-16"
            width="32"
            height="32"
            rx="8"
            fill="#1d3859"
            stroke="#638bbd"
          />
          {i ? (
            <RadioTower x="-10" y="-10" size={20} />
          ) : (
            <Wifi x="-10" y="-10" size={20} />
          )}
          <text
            y="5"
            x={i ? 32 : -32}
            textAnchor="middle"
            fontSize="11"
            fill="currentColor"
          >
            {i ? "RX" : "TX"}
          </text>
        </g>
      ))}
      {zones.map(([s, x, y]) => {
        const active = s === location;
        return (
          <g
            key={s}
            role="button"
            className="zone"
            tabIndex={0}
            aria-label={s + " bölgesinden kayıt aç"}
            transform={`translate(${x} ${y})`}
            onClick={() => onZone(s)}
            onKeyDown={(e) => {
              if (["Enter", " "].includes(e.key)) {
                e.preventDefault();
                onZone(s);
              }
            }}
          >
            <title>{s} bölgesinden kayıt aç</title>
            <circle r="39" fill="transparent" />
            {active ? (
              <>
                <circle r="77" fill="url(#aura)" pointerEvents="none" />
                <circle
                  className="ring"
                  r="39"
                  stroke="#28dec1"
                  strokeOpacity=".4"
                  fill="none"
                />
                <circle
                  r="28"
                  stroke="#37f4d7"
                  fill="#37f4d7"
                  fillOpacity=".18"
                />
                <circle r="20" fill="#46f4d2" />
                <UserRound
                  x={-12}
                  y={-12}
                  size={24}
                  color="#072b2b"
                  strokeWidth="2.5"
                />
                <rect
                  x={-12}
                  y="31"
                  width="24"
                  height="21"
                  rx="6"
                  fill="#0d3839"
                  stroke="#35d7b6"
                />
                <text y="46" fill="#6afde2">
                  {s}
                </text>
              </>
            ) : (
              <>
                <circle
                  className="disc"
                  r="19"
                  fill="#1b3145"
                  stroke="#69849d"
                  strokeWidth="1.3"
                />
                <text y="6" fill="#bfd2e8">
                  {s}
                </text>
              </>
            )}
          </g>
        );
      })}
    </svg>
  );
}
