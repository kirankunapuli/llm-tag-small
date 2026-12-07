// Pattern teacher — the browser copy of data/teacher.py.
// Deliberately reads no history_bucket (the real prompt ran use_history = false)
// and matches keywords, so PAYROLL in a payday-advance descriptor fires as hard
// as PAYROLL in an employer descriptor.

export const PAYROLL_TOKENS = ["payroll", "direct dep", "salary", "adp", "gusto", "paychex", "deel"];
export const RENT_TOKENS = ["rent", "apartment", "leasing", "property", "realty"];
export const MGMT_TOKENS = ["mgmt", "management"];
export const THRESHOLD = 0.5;

export const PAYCHECK_RULES = [
  ["descriptor matches a payroll token", 2.8],
  ["direction is credit", 0.8],
  ["code is PPD", 0.9],
  ["amount bucket is medium or high", 0.4],
];
export const RENT_RULES = [
  ["descriptor matches a rent token", 2.9],
  ["direction is debit", 0.7],
  ["amount bucket is high or very_high", 0.5],
  ["descriptor matches mgmt / management", 0.6],
];

const has = (d, toks) => toks.some((t) => d.includes(t));
const sigmoid = (z) => 1 / (1 + Math.exp(-z));

export function teacherReadout(t) {
  const d = t.descriptor.toLowerCase();
  const payFired = [
    has(d, PAYROLL_TOKENS), t.direction === "credit", t.code === "PPD",
    ["medium", "high"].includes(t.amount_bucket),
  ];
  const rentFired = [
    has(d, RENT_TOKENS), t.direction === "debit",
    ["high", "very_high"].includes(t.amount_bucket), has(d, MGMT_TOKENS),
  ];
  const zPay = payFired.reduce((s, f, i) => s + (f ? PAYCHECK_RULES[i][1] : 0), 0) - 2.2;
  const zRent = rentFired.reduce((s, f, i) => s + (f ? RENT_RULES[i][1] : 0), 0) - 2.4;
  const pPay = sigmoid(zPay);
  const pRent = sigmoid(zRent);
  let label = "other", conf = 1 - Math.max(pPay, pRent);
  if (pPay >= THRESHOLD && pPay >= pRent) [label, conf] = ["paycheck", pPay];
  else if (pRent >= THRESHOLD) [label, conf] = ["rent", pRent];
  return { label, conf, pPay, pRent, payFired, rentFired, zPay, zRent };
}

// direction | code | descriptor | amount_bucket | history_bucket
export function parseTuple(text) {
  const parts = text.split("|").map((p) => p.trim());
  const [direction, code, descriptor, amount_bucket, history_bucket] = parts;
  return { direction, code, descriptor, amount_bucket, history_bucket };
}
