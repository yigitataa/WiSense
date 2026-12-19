export const tasks = ["presence", "location", "activity"] as const;
export type Task = (typeof tasks)[number];
export type Label = {
  presence: boolean;
  location: string | null;
  activity: string | null;
};
export type Sample = { id: string; wifi_band?: string; truth: Label };
export type Frame = Sample & {
  signal: number[][];
  time_ms: number[];
  channels: number[];
  duration_ms: number;
  prediction: (Label & { scores: Record<Task, number | null> }) | null;
};
export type Health = {
  model: string | null;
  samples: number;
  band: string;
  environment: string;
};
export type Score = {
  accuracy: number;
  macro_f1: number;
  precision: number;
  recall: number;
  matrix: number[][];
  labels: string[];
  n: number;
};
type Result = {
  history: Record<string, number>[];
  test: Record<Task, Score>;
  epoch: number | null;
  by_band?: Record<string, Record<Task, Score>>;
};
export type Report = {
  best: string | null;
  models: Record<string, Result>;
  deployment?: Result & { selection: Record<Task, { selected: string }> };
};
export const taskName = {
  presence: "İnsan varlığı",
  location: "Konum",
  activity: "Aktivite",
};
const tr: Record<string, string> = {
  Nothing: "Hareketsiz",
  Walking: "Yürüme",
  Rotation: "Dönme",
  Jumping: "Zıplama",
  Waving: "El sallama",
  "Lying Down": "Uzanma",
  "Picking Up": "Yerden alma",
  "Sitting Down": "Oturma",
  "Standing Up": "Ayağa kalkma",
  Present: "Var",
  Empty: "Boş",
};
export function title(label: string) {
  return tr[label] ?? label;
}
export function value(row: Label | undefined | null, key: Task) {
  if (!row) return "—";
  if (key === "presence") return row.presence ? "İnsan var" : "Oda boş";
  if (key === "location") return row.location ? "Bölge " + row.location : "—";
  return row.activity ? title(row.activity) : "—";
}
export const pct = (score?: number | null) =>
  score == null ? "—" : "%" + (score * 100).toFixed(1).replace(".", ",");
export async function get<T>(path: string): Promise<T> {
  const r = await fetch("/api/" + path, { cache: "no-store" });
  if (!r.ok) throw new Error("API yanıt vermedi (" + r.status + ")");
  return r.json();
}
