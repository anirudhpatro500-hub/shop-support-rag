// Demo endpoint for the live page.
// Scores the sample policies by keyword overlap and returns the best
// matching passage with its source. The production pipeline (main.py)
// replaces this with MiniLM embeddings + Pinecone + Gemini.

const POLICIES = [
  { source: "sample-policies.txt", topic: "Returns", text: "Customers can return unused items within 30 days of delivery for a full refund. Items must be in original packaging with tags attached. Refunds are credited to the original payment method within 5 to 7 business days after the returned item reaches our warehouse." },
  { source: "sample-policies.txt", topic: "Shipping", text: "Standard delivery takes 3 to 5 business days and is free on orders above Rs 499. Orders below Rs 499 carry a Rs 49 delivery charge. Express delivery takes 1 to 2 business days and costs Rs 149. We currently deliver within India only." },
  { source: "sample-policies.txt", topic: "Order cancellation", text: "An order can be cancelled free of charge until it is packed. Once packed or shipped, cancellation is not possible, but the item can be returned after delivery under the return policy." },
  { source: "sample-policies.txt", topic: "Damaged items", text: "If an item arrives damaged or defective, report it within 48 hours of delivery with a photo. We will arrange a free pickup and send a replacement or a full refund, as the customer prefers." },
  { source: "sample-policies.txt", topic: "Warranty", text: "Electronics carry a 1-year manufacturer warranty covering manufacturing defects. Accidental damage and water damage are not covered. Warranty claims need the invoice and the product serial number." },
  { source: "sample-policies.txt", topic: "Payments", text: "We accept UPI, credit and debit cards, net banking, and cash on delivery. Cash on delivery is available on orders up to Rs 10,000. EMI is available on credit card orders above Rs 5,000." },
  { source: "sample-policies.txt", topic: "Account and privacy", text: "Customers can download their invoices from the account page. We never sell personal data. Order data is retained for 3 years for tax and warranty purposes." },
];

const STOP = new Set("the a an is are do does can i my me to of for in on and or what how when where".split(" "));

function stem(word) {
  return word.length > 3 && word.endsWith("s") ? word.slice(0, -1) : word;
}

function words(text) {
  return text.toLowerCase().replace(/[^a-z0-9 ]/g, " ").split(/\s+/)
    .filter((w) => w && !STOP.has(w)).map(stem);
}

async function geminiAnswer(question, context) {
  const key = process.env.GOOGLE_API_KEY;
  if (!key) return null;
  const model = process.env.GEMINI_MODEL || "gemini-3.5-flash-lite";
  const prompt =
    "You are a customer support assistant. Answer using ONLY the company information below.\n" +
    'If the answer is not there, say: "I don\'t have that information in the company documents."\n\n' +
    "COMPANY INFORMATION\n" + context + "\n\nQUESTION: " + question + "\n\nANSWER:";
  const response = await fetch(
    "https://generativelanguage.googleapis.com/v1beta/models/" + model + ":generateContent",
    {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-goog-api-key": key },
      body: JSON.stringify({ contents: [{ parts: [{ text: prompt }] }] }),
    }
  );
  if (!response.ok) return null;
  const data = await response.json();
  const parts = data.candidates && data.candidates[0] && data.candidates[0].content.parts;
  const text = (parts || []).map((p) => p.text || "").join("").trim();
  return text || null;
}

module.exports = async (req, res) => {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  if (req.method === "OPTIONS") return res.status(204).end();
  if (req.method !== "POST") return res.status(405).json({ error: "POST only" });

  const question = String((req.body && req.body.question) || "").trim();
  if (!question) return res.status(400).json({ error: "question is required" });
  if (question.length > 500) return res.status(400).json({ error: "question too long" });

  const query = words(question);
  let best = null;
  for (const policy of POLICIES) {
    const topicWords = new Set(words(policy.topic));
    const haystack = new Set(words(policy.text));
    const score = query.reduce(
      (total, w) => total + (topicWords.has(w) ? 3 : 0) + (haystack.has(w) ? 1 : 0), 0
    );
    if (!best || score > best.score) best = { policy, score };
  }

  if (!best || best.score === 0) {
    return res.status(200).json({
      answer: "I don't have that information in the company documents.",
      sources: [],
      mode: "demo",
    });
  }

  const userContext = String((req.body && req.body.context) || "").slice(0, 12000);
  const context = userContext || POLICIES.map((p) => p.topic + ": " + p.text).join("\n\n");
  const generated = await geminiAnswer(question, context).catch(() => null);
  return res.status(200).json({
    answer: generated || best.policy.text,
    sources: [{ source: best.policy.source, topic: best.policy.topic }],
    mode: generated ? "gemini" : "demo",
  });
};
