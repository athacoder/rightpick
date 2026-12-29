import byLength from "../../results/by length.json";
import ratio from "../../results/ratio over 2.json";

export const PAID = ["random traffic", "A/B test", "pooled"] as const;
export type Paid = (typeof PAID)[number];
interface Read { scores: number[]; pick: number; "pick loses": number }
interface Outcome { wrong: number; loss: number }
export interface Result {
  train: number; later: number; users: number; videos: number;
  names: string[];
  quality: number[];
  log: Record<string, Read>;
  paid: Record<Paid, { sizes: number[]; outcomes: Outcome[]; enough: number | null }>;
  pairs: Record<string, number | Record<string, number>>;
}
export type Label = "by length" | "ratio over 2";
export const RESULTS = { "by length": byLength, "ratio over 2": ratio } as unknown as Record<Label, Result>;

export const NAMES: Record<string, string> = {
  chance: "Random videos",
  "most shown": "Most shown",
  "best rate, doubt 20": "Best like rate, 20",
  "best rate, doubt 200": "Best like rate, 200",
  "like videos, 20": "Similar videos, 20",
  "like videos, 200": "Similar videos, 200",
  "like users, 50": "Similar people, 50",
  "like users, 500": "Similar people, 500",
  "ease, 100": "EASE, 100",
  "ease, 1000": "EASE, 1000",
  "factors, 16": "Factors, 16",
  "factors, 64": "Factors, 64",
  "shown factors, 8": "Shown-only factors, 8",
  "shown factors, 32": "Shown-only factors, 32",
};

/** Places from best to worst; equal scores keep the order of the list. */
export const order = (scores: number[]) => scores.map((_, i) => i).sort((a, b) => scores[b]! - scores[a]! || a - b);
