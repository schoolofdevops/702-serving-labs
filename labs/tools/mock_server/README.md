# Mock streaming server

A small, deterministic CPU server that speaks the chat completions API with server-sent event streaming, a usage block, optional logprobs, request limits and cancellation (it counts a client that closes the connection). Python standard library only.

It is a correctness fixture for building and testing clients. Its pauses between events are fixed numbers: **read no latency from it.** A token here is one whitespace-separated word.

Run it: `./m1/start-endpoint.sh mock` or `./m2/start-endpoint.sh mock` from the `labs` folder, or `uv run python tools/mock_server/mock_server.py --help`.
Test it: `uv run pytest` from the `labs` folder.

Added for module 2: the completion format (`/v1/completions`), a `response_format` of type `json_schema` (the reply is a small canned JSON, cut at the length limit like a real reply), thinking text in a `reasoning` or `reasoning_content` delta field (`--reasoning`), an error body with the four fields (`message`, `type`, `param`, `code`), a `/metrics` gauge named like vLLM's running-requests metric, and four faults you switch on per request with the header `X-Mock-Fault`: `bad-schema`, `http500`, `midstream-error` and `stall`. A real server has no such header; the mock has it because a real server cannot fail on demand.
