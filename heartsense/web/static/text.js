// Every plain-language explanation in one place, so wording is easy to review.
export const KIND = {
  N: { name: "Normal pattern", short: "Normal pattern", what: "The beat started in the usual place and travelled through the heart along the usual path. In this dataset the group also includes beats with a known wiring delay (bundle branch block), so “normal” here doesn't always mean a healthy heart.",
       result: "This beat looks like the normal beats the model learned from." },
  S: { name: "Early beat from the upper heart", short: "Early, upper heart", what: "Also called a supraventricular ectopic beat. It starts early, somewhere in the upper chambers. The shape often looks normal; what gives it away is arriving too soon.",
       result: "This beat seems to have come earlier than expected, in a way the model links to the upper chambers." },
  V: { name: "Extra beat from the lower heart", short: "Extra, lower heart", what: "Also called a ventricular ectopic beat. It starts in the lower chambers, so it spreads more slowly and looks wide and tall. Many people have some of these.",
       result: "This beat has a wide shape that the model links to the lower chambers." },
  F: { name: "Blended beat", short: "Blended beat", what: "Also called a fusion beat. A normal beat and an extra one happen at the same moment, so the shape is a mix of both.",
       result: "This beat looks like a mix of a normal beat and an extra one." },
  Q: { name: "Unknown or paced beat", short: "Unknown or paced", what: "Beats started by a pacemaker, or that the cardiologists could not place in another group. In this dataset nearly all are paced.",
       result: "This beat looks like the paced or unclassified beats in the dataset." },
};

export const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
export const pct = v => v > .995 && v < 1 ? "over 99%" : v < .005 && v > 0 ? "under 1%" : `${Math.round(v * 100)}%`;
export const num = v => v.toLocaleString("en-GB");
export const many = (n, one, more = one + "s") => `${num(n)} ${n === 1 ? one : more}`;
export const clock = s => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;

export function verdict(r) {
  const { beats, flagged, unsure } = r.summary;
  const head = !flagged ? "Every beat was classified as a normal pattern"
    : flagged === beats ? `All ${num(beats)} beats show a potentially abnormal pattern`
    : `${num(flagged)} of ${num(beats)} beats ${flagged === 1 ? "shows" : "show"} a potentially abnormal pattern`;
  const body = flagged
    ? "This means the model placed them in a group other than normal. It can't say why they look different or whether it matters. Further clinical assessment may be appropriate, and a doctor can tell you if it is."
    : "The model didn't flag anything. That is not an all-clear: it misses some unusual beats, and an ECG can't show everything about a heart.";
  const doubt = unsure ? ` The model was unsure about ${many(unsure, "beat")}.` : "";
  return { head, body: body + doubt };
}
