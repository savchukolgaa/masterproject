// Thin client for the FastAPI service. No model logic: it only sends and receives JSON.

export class ApiError extends Error {
  constructor(status, errors) {
    super(errors.map((e) => e.msg).join("; ") || `HTTP ${status}`);
    this.status = status;
    this.errors = errors; // [{field, code, msg}]
  }
}

// 422 bodies use one shape for pydantic and predictor errors:
// {"detail": [{"loc": ["body", "<field>"], "msg": "...", "type": "<code>"}]}
function parseErrors(body) {
  const detail = body && body.detail;
  if (!Array.isArray(detail)) {
    return [{ field: null, code: "http", msg: typeof detail === "string" ? detail : "" }];
  }
  return detail.map((d) => {
    const loc = Array.isArray(d.loc) ? d.loc : [];
    return { field: loc.length > 1 ? String(loc[1]) : null, code: d.type || "", msg: d.msg || "" };
  });
}

async function request(path, options) {
  const res = await fetch(path, options);
  let body = null;
  try { body = await res.json(); } catch { /* empty or non-JSON body */ }
  if (!res.ok) throw new ApiError(res.status, parseErrors(body));
  return body;
}

export const getMeta = () => request("/meta");

export const predict = (config) => request("/predict", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(config),
});

// Measured comparison and recommendation (#26).
export const getCompare = (taskType) =>
  request(taskType ? `/compare?task_type=${encodeURIComponent(taskType)}` : "/compare");

export const recommend = (constraints) => request("/recommend", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(constraints),
});
