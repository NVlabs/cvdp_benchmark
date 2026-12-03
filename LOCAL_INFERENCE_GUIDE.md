# Local Inference Guide

This guide explains how to use the local inference feature for running CVDP benchmarks with local models instead of API-based models.

## Overview

For saved text completions, use `local_export` / `local_import` as described
below. The legacy `--answers` option instead replays complete file maps saved
in `prompt_response.jsonl`; these formats are different.

## Legacy file-map replay

Legacy `--answers` replay is supported only by the native runner. Harbor export,
execution, and report import (`--convert-to-harbor`, `--run-with-harbor`, and
`--harbor-report`) reject `--answers`.

Each nonblank JSONL line contains exactly one dataset ID with `input` and
`output` file mappings. `input` holds the starting files and `output` holds
complete replacement contents, not unified diffs:

```json
{"cvdp_copilot_synthetic_0001": {"input": {"rtl/dut.sv": "original file text"}, "output": {"rtl/dut.sv": "replacement file text"}}}
```

```bash
python run_benchmark.py -f dataset.jsonl --answers prompt_response.jsonl -p fresh_replay
# Replay only one record from the file:
python run_benchmark.py -f dataset.jsonl --answers prompt_response.jsonl \
  --id cvdp_copilot_synthetic_0001 -p fresh_single_replay
```

Replay loads task metadata and harnesses from `-f`, evaluates only the supplied
IDs, and records `answers_replay` as the evaluation source with golden mode
disabled. It does not generate responses or invoke an agent. Objective tasks
with a Docker Compose harness do not create a model client; comprehension or other
subjective scoring can still require its configured evaluator. Read-only answer
files are supported. `--llm` and `--model`
are unnecessary; when supplied, they do not generate responses or change the
replay source label.

Use a fresh output prefix: cached reports and existing task workspaces are
rejected. Duplicate/unknown IDs, invalid file maps, and a missing selected ID
are rejected before execution. `--answers` cannot be combined with agent
execution, dataset transformations, refinement, `--no-patch`, report-only
regeneration, or the local-inference completion-file option.

Legacy file maps support standard copilot and agentic tasks. They cannot
reconstruct a heavy Git repository or its edits, so heavy replay is rejected.
Older answer files may already contain the original text instead of a
replacement because of the former nondeterministic writer; upgrading cannot
recover lost candidate text. Regenerate such files from the original candidate.
Preparation-time records also do not capture later agent edits; supply the
actual final file maps when replaying agent-generated candidates.

## Completion export/import

The local inference feature provides a two-step process for non-agentic evaluation:

1. **Export Phase**: Generate a JSONL file containing all unique prompts with problem IDs
2. **Import Phase**: Read responses from a JSONL file and evaluate them

This allows you to run inference on your local models without modifying the core evaluation logic.

## Supported Modes

- **Non-Agentic Mode Only**: Local inference is only supported for non-agentic datasets and cannot be used with the `--agent` flag
- **Full Compatibility**: Works with single runs, multi-sampling, and all evaluation features

## File Formats

### Prompt Export Format (JSONL)
```json
{
  "id": "cvdp_copilot_H.264_encoder_0004",
  "prompt": "System: You are a helpful assistant...\n\nUser: Create a counter..."
}
```

### Response Import Format (JSONL)
```json
{
  "id": "cvdp_copilot_H.264_encoder_0004",
  "completion": "module counter(\n  input clk,\n  output [7:0] count\n);\n  // Your code here\nendmodule"
}
```

**Multi-Sampling**: For multiple samples, include multiple lines with the same `id` but different `completion` values. Each sample will use a different completion based on the sample index.

## Basic Usage

### Export Prompts
```bash
python run_benchmark.py -f dataset.jsonl \
  --model local_export \
  --prompts-responses-file prompts.jsonl \
  --llm \
  --prefix experiment1
```

### Import Responses
```bash
python run_benchmark.py -f dataset.jsonl \
  --model local_import \
  --prompts-responses-file responses.jsonl \
  --llm \
  --prefix experiment1
```

### Multi-Sampling
```bash
# Export (same command - automatically deduplicated)
python run_samples.py -f dataset.jsonl \
  --model local_export \
  --prompts-responses-file prompts.jsonl \
  --samples 5 \
  --prefix experiment1

# Import with multiple completions per problem
python run_samples.py -f dataset.jsonl \
  --model local_import \
  --prompts-responses-file responses.jsonl \
  --samples 5 \
  --prefix experiment1
```

## Workflow Steps

### Step 1: Export Prompts
```bash
python run_benchmark.py -f your_dataset.jsonl \
  --model local_export \
  --prompts-responses-file prompts.jsonl \
  --llm
```
Creates `prompts.jsonl` with unique prompts. Export mode skips evaluation for performance.

### Step 2: Run Local Inference
Process the exported prompts with your local model and create a `responses.jsonl` file:
- Store raw completion text (not JSON) - the system will parse it automatically
- Use the same `id` values from the exported prompts

### Step 3: Import and Evaluate
```bash
python run_benchmark.py -f your_dataset.jsonl \
  --model local_import \
  --prompts-responses-file responses.jsonl \
  --llm
```
Runs full evaluation using the same harnesses and metrics as normal runs.

## Key Features

- **Fast Export**: Skips Docker evaluation, only generates prompts
- **Full Evaluation**: Import mode runs complete benchmarking 
- **Multi-Sampling**: Supports multiple completions per problem with strict sample-based selection
- **Same Parsing**: Uses identical response parsing as API models

## Limitations

1. **Non-Agentic Mode Only**: Not supported for agentic datasets or agent-based workflows
2. **Manual Process**: You must manually run inference between export and import steps
3. **Raw Text Format**: Responses should be raw completion text, not pre-structured JSON

## Troubleshooting

### Common Issues

**"No response found for problem ID"**
- Ensure your responses.jsonl has matching `id` values from exported prompts
- Check JSON formatting with `id` and `completion` fields

**"requires --prompts-responses-file"**
- Both `local_export` and `local_import` models require this argument

**"Local inference modes are not compatible with --agent"**
- Local inference only works with non-agentic mode (`--llm` without `--agent`)

**Export mode output**
- Shows: `"Skipping evaluation - model does not require harness execution (export mode)"`
- This is expected - check that your prompts file was created
- No evaluation report is generated (no tests were run)

**"Insufficient completions for problem"**
- You're running more samples than you have completions for some problems
- Solution: Either provide more completions in your JSONL file, or run fewer samples
- Example: Running 5 samples requires 5 completions per problem ID

### Response Format
- Use **raw completion text**, not JSON structures
- The system automatically handles single-file vs multi-file responses
- For multiple files, the parser will extract code blocks or structured content

### Multi-Sampling Behavior
- Each sample (sample_1, sample_2, etc.) automatically uses a different completion
- Selection is based on sample index: sample_1 uses 1st completion, sample_2 uses 2nd, etc.
- **Error if insufficient completions**: If you run more samples than provided completions, the system will fail with a clear error message
