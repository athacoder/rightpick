import { useEffect, useMemo, useState } from "react";
import { type Label, NAMES, order, PAID, type Paid, type Result, RESULTS } from "./results";

const num = (v: number) => v.toLocaleString("en-US");
const pct = (v: number) => `${Math.round(v * 100)}%`;
const short = (v: number) => (v >= 1e6 ? `${v / 1e6}M` : v >= 1e4 ? `${v / 1e3}K` : num(v));
const TESTS = { hits: "Hits", reweighted: "Reweighted", replay: "Replay" } as const;
type Test = keyof typeof TESTS;
const LABELS: Record<Label, string> = { "by length": "Watched longer than most", "ratio over 2": "Watched over twice" };
const WAYS: Record<Paid, string> = { "random traffic": "Random videos", "A/B test": "A/B test", pooled: "Mixed top 10s" };

export function App() {
  const [label, setLabel] = useState<Label>("by length");
  const liked = <Choice legend="“Liked” means" options={LABELS} value={label} onChange={setLabel} />;
  return (
    <>
      <Order result={RESULTS[label]}>{liked}</Order>
      <main>
        <Price result={RESULTS[label]}>{liked}</Price>
        <Method />
        <Doubts />
      </main>
    </>
  );
}

function Choice<T extends string>({ legend, options, value, onChange }: { legend: string; options: Record<T, string>; value: T; onChange: (v: T) => void }) {
  return (
    <fieldset>
      <legend>{legend}</legend>
      <div className="choice">
        {(Object.keys(options) as T[]).map((k) => (
          <button key={k} type="button" aria-pressed={k === value} onClick={() => onChange(k)}>{options[k]}</button>
        ))}
      </div>
    </fieldset>
  );
}

/** The log's order of the recommenders beside the true one. Every crossing is a pair in the wrong order. */
function Order({ result, children }: { result: Result; children: React.ReactNode }) {
  const [test, setTest] = useState<Test>("hits");
  const [same, setSame] = useState(false);
  const [over, setOver] = useState<number | null>(null);
  const narrow = useNarrow();
  const way = same ? `${test}, same videos` : test;
  const { scores, pick, "pick loses": loses } = result.log[way]!;
  const wrong = result.pairs[way] as number;
  const { quality, names } = result;
  const left = order(scores), right = order(quality);
  const best = right[0]!, good = loses <= 0.02;
  const name = (i: number) => NAMES[names[i]!]!;

  const W = narrow ? 350 : 700, row = narrow ? 30 : 34, top = 40, H = top + row * names.length;
  const a = narrow ? 34 : 214, b = narrow ? 138 : 446;
  const y = (place: number) => top + row * (place + 0.5);
  const kind = (i: number) => (i === pick && !good ? "pick" : i === best || i === pick ? "best" : "");
  const at = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const place = Math.floor((((e.clientY - r.top) / r.height) * H - top) / row);
    const list = ((e.clientX - r.left) / r.width) * W < (a + b) / 2 ? left : right;
    setOver(list[place] ?? null);
  };
  return (
    <header>
      <div className="say">
        <p className="brand">Rightpick</p>
        <h1>A viewing log is a poor judge of recommenders</h1>
        <p className="lead">
          Teams pick a recommender by testing it on what people watched before. Here the true answer is known, because {num(result.users)} people
          were shown nearly all of {num(result.videos)} videos. Lines that cross are pairs the log put in the wrong order.
        </p>
        {children}
        <Choice legend="Test on the log" options={TESTS} value={test} onChange={setTest} />
        <label className="tick">
          <input type="checkbox" checked={same} onChange={(e) => setSame(e.target.checked)} />
          Rank only the {num(result.videos)} videos of the true answer
        </label>
      </div>
      <figure>
        <p className="result" aria-live="polite">
          <b>{pct(wrong)}</b> of pairs in the wrong order. A coin gets 50%.{" "}
          {pick === best || loses === 0
            ? <>The test picks <strong>{name(pick)}</strong>, the true best.</>
            : <>The test picks <strong>{name(pick)}</strong>, which gives {pct(loses)} fewer liked videos than the best.</>}
        </p>
        <svg viewBox={`0 0 ${W} ${H}`} role="img" onPointerMove={at} onPointerDown={at} onPointerLeave={() => setOver(null)}
          aria-label={`Order by the log: ${left.map(name).join("; ")}. True order: ${right.map(name).join("; ")}.`}>
          <text x={narrow ? 0 : a - 14} y={18} textAnchor={narrow ? "start" : "end"} className="head">{narrow ? "Log" : "Order by the log"}</text>
          <text x={b + 14} y={18} className="head">True order</text>
          <text x={W} y={18} textAnchor="end" className="head">Liked</text>
          {[...names.keys()].sort((p, q) => rank(p) - rank(q)).map((i) => {
            const l = y(left.indexOf(i)), r = y(right.indexOf(i)), mid = (a + b) / 2;
            return (
              <g key={i} className={`one ${kind(i)} ${over === i ? "over" : over !== null ? "under" : ""}`}>
                <path d={`M${a},${l} C${mid},${l} ${mid},${r} ${b},${r}`} />
                <g style={{ transform: `translateY(${l}px)` }}>
                  <circle cx={a} r={4.5} />
                  <text x={a - 14} y={5} textAnchor="end">{narrow ? left.indexOf(i) + 1 : name(i)}</text>
                </g>
                <g style={{ transform: `translateY(${r}px)` }}>
                  <circle cx={b} r={4.5} />
                  <text x={b + 14} y={5}>{name(i)}</text>
                  <text x={W} y={5} textAnchor="end">{pct(quality[i]!)}</text>
                </g>
              </g>
            );
          })}
        </svg>
        <p className="legend">
          <span><i className="best" /> True best</span>
          {!good && <span><i className="pick" /> The test’s pick</span>}
          <span>Liked: share of each person’s top 10 that they liked</span>
          <span>Pairs less than 2% apart are not counted. A tie on the log counts as wrong</span>
        </p>
        <details>
          <summary>All the numbers</summary>
          <div className="scroll">
            <table>
              <thead><tr><th>Recommender</th><th>Truly liked</th><th>Score on the log</th></tr></thead>
              <tbody>{right.map((i) => <tr key={i}><td>{name(i)}</td><td>{(quality[i]! * 100).toFixed(1)}%</td><td>{scores[i]!.toFixed(4)}</td></tr>)}</tbody>
            </table>
          </div>
        </details>
      </figure>
    </header>
  );

  /** Coloured lines are drawn last, so they lie on top. */
  function rank(i: number) { return over === i ? 2 : kind(i) ? 1 : 0; }
}

/** How often the pick is wrong, by the number of videos shown on purpose. */
function Price({ result, children }: { result: Result; children: React.ReactNode }) {
  const [field, setField] = useState<"all" | "two">("all");
  const [step, setStep] = useState(3);
  const narrow = useNarrow();
  const { paid, pairs, quality, names } = result;
  const sizes = paid["random traffic"].sizes;
  const wrong = (way: Paid, n: number): number | undefined =>
    field === "all" ? paid[way].outcomes[paid[way].sizes.indexOf(n)]?.wrong : (pairs[way] as Record<string, number>)[n];
  const shown = sizes.filter((n) => PAID.some((w) => wrong(w, n) !== undefined));
  const i = Math.min(step, shown.length - 1), now = shown[i]!;
  const W = narrow ? 350 : 820, H = narrow ? 300 : 380, L = 46, R = narrow ? 14 : 30, T = 14, B = 52;
  const x = (k: number) => L + (k / (shown.length - 1)) * (W - L - R);
  const y = (v: number) => T + (1 - v) * (H - T - B);
  const { pooled, "random traffic": random } = paid;
  const best = Math.max(...quality), chance = quality[names.indexOf("chance")]!;
  const all = field === "all";
  return (
    <section>
      <h2>Showing videos on purpose works. Which videos you show sets the price</h2>
      <p>
        Mix the top 10s of all 14 recommenders, show videos from that mix, and one view tests every recommender that chose the video.
        Picking wrong at most 5% of the time took {num(pooled.enough!)} such views, against {num(random.enough!)} random ones.
        An A/B test gives each person one recommender’s list. With {num(result.users)} people it never got there.
      </p>
      <div className="controls">
        {children}
        <Choice legend="Choosing" options={{ all: "The best of 14", two: "The better of two" }} value={field} onChange={setField} />
      </div>
      <div className="price">
        <figure>
          <figcaption>{all ? "Chance that the pick loses more than 2% of the best one’s liked videos" : "Chance that the worse of two is picked, average of all pairs"}</figcaption>
          <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Chance of a wrong pick by videos shown, for three ways of choosing them. The same numbers are in the table below."
            onPointerMove={(e) => {
              const r = e.currentTarget.getBoundingClientRect();
              const k = ((((e.clientX - r.left) / r.width) * W - L) / (W - L - R)) * (shown.length - 1);
              setStep(Math.min(shown.length - 1, Math.max(0, Math.round(k))));
            }}>
            {[0, 0.25, 0.5, 0.75, 1].map((v) => (
              <g key={v}><line x1={L} x2={W - R} y1={y(v)} y2={y(v)} className="grid" /><text x={L - 8} y={y(v) + 5} textAnchor="end">{pct(v)}</text></g>
            ))}
            {all && <><line x1={L} x2={W - R} y1={y(0.05)} y2={y(0.05)} className="limit" /><text x={L + 6} y={y(0.05) - 7}>5% wrong</text></>}
            <line x1={x(i)} x2={x(i)} y1={T} y2={H - B} className="cross" />
            {shown.map((n, k) => (!narrow || k % 2 === 0) && <text key={n} x={x(k)} y={H - B + 22} textAnchor="middle">{short(n)}</text>)}
            <text x={(L + W - R) / 2} y={H - 6} textAnchor="middle">Videos shown on purpose</text>
            {PAID.map((w) => {
              const points = shown.flatMap((n, k) => { const v = wrong(w, n); return v === undefined ? [] : [[x(k), y(v)] as const]; });
              return (
                <g key={w} className={`way ${key(w)}`}>
                  <polyline points={points.map((p) => p.join(",")).join(" ")} />
                  {points.map(([px, py], k) => <circle key={k} cx={px} cy={py} r={k === i ? 6 : 4} />)}
                </g>
              );
            })}
          </svg>
        </figure>
        <div className="readout">
          <label>Videos you can show <b>{num(now)}</b>
            <input type="range" min={0} max={shown.length - 1} value={i} onChange={(e) => setStep(Number(e.target.value))} aria-valuetext={`${num(now)} videos`} />
          </label>
          <dl aria-live="polite">
            {PAID.map((w) => {
              const v = wrong(w, now);
              return <div key={w}><dt><i className={key(w)} /> {WAYS[w]}</dt><dd>{v === undefined ? <small>{w === "A/B test" ? "too few people" : "not run"}</small> : <><b>{pct(v)}</b> wrong</>}</dd></div>;
            })}
          </dl>
          <p className="soft">
            The best recommender’s videos are liked {pct(best)} of the time, random ones {pct(chance)}. The closer the field, the more views it takes.
          </p>
        </div>
      </div>
      <details>
        <summary>All the numbers</summary>
        <div className="scroll">
          <table>
            <thead><tr><th>Videos shown</th>{PAID.map((w) => <th key={w}>{WAYS[w]}</th>)}</tr></thead>
            <tbody>{shown.map((n) => <tr key={n}><td>{num(n)}</td>{PAID.map((w) => { const v = wrong(w, n); return <td key={w}>{v === undefined ? "–" : pct(v)}</td>; })}</tr>)}</tbody>
          </table>
        </div>
      </details>
      <p className="soft">Only these sizes were tried, so the true price lies between one that failed and the next. Each is an average of {all ? "1,000 draws" : "200 draws for each pair"}.</p>
    </section>
  );
}

const key = (w: Paid) => w.replace(/\W/g, "").toLowerCase();

function Method() {
  const r = RESULTS["by length"];
  return (
    <section className="split">
      <div>
        <h2>How the right answer is known</h2>
        <p>
          <a href="https://kuairec.com">KuaiRec</a> holds two tables from a Chinese video app. One is an ordinary log. In the other, {num(r.users)} people
          were shown nearly all of {num(r.videos)} videos. The two share no pair of person and video, so no recommender has seen the answers.
        </p>
        <p>
          Fourteen recommenders learned from the first {num(r.train)} views of the log. The {num(r.later)} later ones served as the log test.
        </p>
      </div>
      <div className="scroll">
        <table className="words">
          <tbody>
            <tr><th scope="row">Hits</th><td>Liked views of the later log that are in the top 10. The usual test.</td></tr>
            <tr><th scope="row">Reweighted</th><td>The same, but a view of a rarely shown video counts for more.</td></tr>
            <tr><th scope="row">Replay</th><td>Share liked among the top-10 videos that the later log contains.</td></tr>
            <tr><th scope="row">Watched longer than most</th><td>More seconds than 70% of views of videos about as long.</td></tr>
            <tr><th scope="row">Watched over twice</th><td>More than twice the video’s length. This mostly finds short videos.</td></tr>
            <tr><th scope="row">Number after a name</th><td>The recommender’s setting, such as how many similar people it asks. Two settings of one kind count as two recommenders.</td></tr>
          </tbody>
        </table>
      </div>
    </section>
  );
}

function Doubts() {
  return (
    <section>
      <h2>Reasons to doubt it</h2>
      <ul>
        <li><b>One rule was changed after a first run.</b> “Watched longer than most” compared shares of a video’s length, and videos of 70 to 80 seconds slipped through. It now compares seconds. The first results were thrown away. The other rule never changed.</li>
        <li><b>The field is close.</b> Under the first rule the best recommender leads the next by less than one point. It stays best in 94% of 4,000 redraws of the people.</li>
        <li><b>Nobody chose these videos.</b> The app put them into people’s feeds, mostly in the same weeks as the log. This is not a test of the future.</li>
        <li><b>One app, one country, summer 2020.</b></li>
      </ul>
      <p>
        That logs rank recommenders badly on this data was <a href="https://arxiv.org/abs/2202.10842">shown before</a>. What is measured here is how often the choice is wrong and what a right one costs.
      </p>
      <p className="soft">Data: Gao et al., KuaiRec, CIKM 2022, CC BY-SA 4.0.</p>
    </section>
  );
}

/** Charts are redrawn, not shrunk, on a phone, so their labels stay readable. */
function useNarrow() {
  const query = useMemo(() => window.matchMedia("(max-width: 620px)"), []);
  const [narrow, setNarrow] = useState(query.matches);
  useEffect(() => {
    const update = () => setNarrow(query.matches);
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, [query]);
  return narrow;
}
