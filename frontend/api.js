async function request(path, payload, timeout = 15000, signal) {
  const deadline = AbortSignal.timeout(timeout);
  const options = { signal: signal ? AbortSignal.any([signal, deadline]) : deadline };
  if (payload !== undefined) {
    Object.assign(options, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  }
  let response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    if (error.name === "TimeoutError") throw new Error("The request timed out. Try again.");
    throw new Error("Could not reach the Order Intelligence API. Check that the server is running.");
  }
  if (!response.ok) {
    if (response.status === 422) throw new Error("Check the input values and try again.");
    throw new Error(`The API could not complete this request (HTTP ${response.status}). Try again.`);
  }
  return response.json();
}
