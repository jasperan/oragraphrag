// Link weights per question, in the order the page lists the axes: causal, taxonomic, temporal,
// definitional, exemplification. The questions are from benchmarks/suites/axis_intent.jsonl; the
// weights are sigmoid(8 * cos(question, axis)) with all-MiniLM-L12-v2 and the axis vectors of
// src/oragraphrag/embed.py.
const WEIGHTS = [
  [0.91, 0.11, 0.42, 0.56, 0.45],
  [0.16, 0.87, 0.39, 0.46, 0.61],
  [0.09, 0.75, 0.92, 0.25, 0.48],
  [0.19, 0.51, 0.43, 0.89, 0.45],
  [0.25, 0.69, 0.15, 0.56, 0.88],
];

const rows = document.querySelectorAll(".axes > div");
const facts = document.querySelectorAll(".links li");

function show(input) {
  const weights = WEIGHTS[input.value];
  const question = input.nextElementSibling.textContent;
  weights.forEach((w, i) => {
    rows[i].style.setProperty("--w", w);
    rows[i].querySelector("dd").textContent = w.toFixed(2);
    facts[i].style.setProperty("--w", w);
  });
  document.getElementById("asked").textContent = question;
  const top = weights.indexOf(Math.max(...weights));
  return `${rows[top].querySelector("dt").textContent} links weigh most, ${weights[top].toFixed(2)}`;
}

document.querySelector(".questions").addEventListener("change", (e) => {
  document.getElementById("said").textContent = show(e.target);
});
// A reload can restore another choice.
show(document.querySelector(".questions input:checked"));

const copy = document.getElementById("copy");
copy.hidden = !navigator.clipboard;
copy.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(document.getElementById("cmds").textContent);
    copy.textContent = "Copied";
  } catch {
    copy.textContent = "Copy failed, select the text";
  }
  setTimeout(() => (copy.textContent = "Copy commands"), 2500);
});
