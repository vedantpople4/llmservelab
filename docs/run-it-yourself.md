# Run it yourself

Everything here runs on your own machine. Pick the row that matches what you have.

| You have | Run | Time | What you get |
|---|---|---|---|
| Any computer, no model | `make reproduce-mock` | ~15 min | The paper's whole pipeline on a built-in fake server, every figure under a "not representative" banner |
| A laptop with a local model (Ollama, LM Studio, llama.cpp, MLX) | `llmserve try ...` | ~15 min | FIFO, WAAS and no gateway compared on your model, sized to your machine |
| An NVIDIA GPU | vLLM, then `llmserve try --kind vllm ...` | ~15 min | The same comparison on the engine the paper studies |
| An Apple-silicon Mac | vllm-metal, then `make reproduce` | ~54 h | The paper's full matrix ([Mac runbook](runbooks/mac.md)) |

## 1. Install

```bash
git clone https://github.com/vedantpople4/llmservelab && cd llmservelab
curl -LsSf https://astral.sh/uv/install.sh | sh     # if you don't have uv
uv sync --extra dev --extra mock
```

Python 3.11 or newer. `uv sync` creates the virtual environment and installs everything,
including the tokenizer the harness uses to size prompts.

## 2. No model: the mock pipeline

```bash
make reproduce-mock
```

It starts a simulated model server, runs small copies of the paper's experiments, and writes the
report and figures to `results/mock/report/`. This checks that the software works. The numbers
are from a simulator and say nothing about real models.

## 3. Your laptop and a local model

Start a model server, then point `llmserve try` at it. A 1B to 4B model is plenty. Smaller
models make each run faster without changing what the comparison shows.

**Ollama** (macOS, Linux, Windows):

```bash
ollama pull qwen2.5:1.5b
OLLAMA_NUM_PARALLEL=4 OLLAMA_CONTEXT_LENGTH=4096 ollama serve      # leave this running
uv run llmserve try --kind ollama --endpoint http://localhost:11434/v1 --model qwen2.5:1.5b
```

**LM Studio**: load a model, start the local server (Developer tab), then

```bash
uv run llmserve try --kind lmstudio --endpoint http://localhost:1234/v1 --model <model id from the server tab>
```

**llama.cpp**:

```bash
llama-server -m path/to/model.gguf --port 8080 --parallel 4 -c 16384
uv run llmserve try --kind llamacpp --endpoint http://localhost:8080/v1 --model path/to/model.gguf
```

**MLX** (Apple silicon):

```bash
uv pip install mlx-lm
mlx_lm.server --model mlx-community/Qwen2.5-1.5B-Instruct-4bit --port 8080
uv run llmserve try --kind mlx --endpoint http://localhost:8080/v1 --model mlx-community/Qwen2.5-1.5B-Instruct-4bit
```

### What `llmserve try` does

1. **Sizes the load to your machine.** It sends a short burst of requests, 4 at a time, and
   measures how many your server completes per second. That is your machine's capacity.
2. **Runs three setups on identical requests**, 3 minutes each, at 90% of that capacity:
   - **fifo**: a gateway in front of the server lets 4 requests in at a time, first come first
     served
   - **waas**: the same gateway, ordered by the project's scheduler
   - **none**: requests go straight to the server
3. **Prints a table** of P95 time to first token for each request type, with throughput.

The requests are a laptop-sized mix: 60% short chats (64 to 256 prompt tokens), 25% long
documents (1,024 or 2,048 tokens) and 15% long answers (256 or 512 output tokens). Every request
fits a 4,096-token context.

Options: `--slots` to match how many requests your server runs at once (Ollama's
`OLLAMA_NUM_PARALLEL`, llama.cpp's `--parallel`), `--rho 1.2` to overload it, `--minutes` to
run longer. Every run is saved under `results/try/` and can be inspected with
`llmserve analyze <run directory>`.

### An example

Qwen3.5-4B (Q4 GGUF) on `llama-server --parallel 4`, M5 MacBook Air, battery power, 2 minutes
per setup. The probe measured 0.62 req/s, so the comparison ran at 0.56 req/s:

```
setup   interactive  long_context  gen_heavy   tok/s  requests
--------------------------------------------------------------
fifo          3.15s         5.28s      3.45s    52.1        60
waas         14.55s        21.78s     76.32s    40.2        60
none         22.03s        23.05s     21.30s    45.2        60
```

One run per setup, 60 measured requests each, on a laptop that warmed up during the first run
(probe TPOT 23 to 30 ms). Throughput differs by up to 30% between setups, which says the machine
changed between runs, so read this as what the output looks like, not as a result. Run it
twice, plugged in, before drawing conclusions.

### Reading your result

- **Short chats are the line to watch.** If `interactive` is much higher under `fifo` than under
  `none`, the gateway's cap is the bottleneck, as the paper found on the Mac.
- **Compare `waas` with `fifo`** to see whether ordering helps on your machine. Run it twice. On
  a laptop, run-to-run noise, mostly heat, is often as large as the difference.
- **Plug in and close other apps.** Battery power and background work slow the GPU. The paper
  only counts runs on AC power with nothing else on the GPU.

Local servers can't be forced to write an exact number of tokens, and they don't accept token
IDs. The harness adapts: it sends text prompts sized with Qwen2.5's tokenizer and records what
the server actually produced. Results from these servers are development results and never mix
with the paper's.

## 4. An NVIDIA GPU with vLLM

```bash
pip install vllm
vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8000 --max-num-seqs 64 --no-enable-prefix-caching
uv run llmserve try --kind vllm --endpoint http://localhost:8000/v1 --model Qwen/Qwen2.5-1.5B-Instruct --slots 16
```

vLLM forces exact output lengths and takes token-ID prompts, so this is the closest match to the
paper's setup. `docker/compose.yml` starts the same server in Docker. Add
`--long-prefill-token-threshold 256` to `vllm serve` to try the server setting that removed most
of the tail on the Mac.

## 5. The paper's full run on an Apple-silicon Mac

Follow [the Mac runbook](runbooks/mac.md) to install vllm-metal, then
`scripts/run_paper01.sh` and `make reproduce`. It takes about 54 hours and is the only route
whose numbers are comparable with the paper's.

## Going further

- Write your own scheduler: [extending](extending.md) shows one in 17 lines.
- How the measurements work and what makes two numbers comparable: [benchmarking](benchmarking.md).
- How the code fits together: [architecture](architecture.md).
