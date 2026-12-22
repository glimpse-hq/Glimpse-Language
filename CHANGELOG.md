# Changelog

## Unreleased

### Changed

- Bonsai loads faster and uses less memory on macOS. In our tests, Glimpse C1 2B loads in 25 ms instead of 86 and keeps 56 MB while idle instead of 185. Short cleanups take about 10% less time.
- The Bonsai runtime is developed in this repository now.

### Removed

- Unused Bonsai code: the single step API, logit access and the Metal profiler.

## 0.4.2

### Changed

- Bonsai uses less memory and prepares prompts faster. In paired tests, the first Glimpse C1 2B cleanup after prompt prewarming took 26% less time on Windows and 9% less on macOS.

## 0.4.1

### Changed

- `bonsai`: Glimpse C1 writes 2.5 to 3.5 times faster on Intel Iris Xe graphics, from 21 tokens a second to 53 to 74.
- Requires serde_json 1.0.157 or later, which fixes two JSON parsing advisories (RUSTSEC-2026-0649, RUSTSEC-2026-0650).

## 0.4.0

### Changed

- The minimum supported Rust version is 1.100.
- `bonsai`: `Bonsai::prewarm` takes `save_prompt`, and `GenerateOptions` has `save_prompt` (on by default). Off keeps the prompt's state in memory only, for prompts that hold per-request text such as a window title or URL.

### Removed

- `bonsai`: the unused image input code and its `image` dependency (18 fewer crates).

### Fixed

- `bonsai`: loading deletes saved prompt states it can no longer use (from another build, model or adapter) instead of leaving them on disk.
- `bonsai`: chat markers such as `<|im_end|>` inside the system prompt or user text are read as plain text, so the output no longer stops early or drops them. `count_tokens` counts them the same way.
- `bonsai`: setting `cancel` also stops the user text's prefill at its next batch (512 tokens on Metal, 32 on Vulkan), so a request cancelled before it starts returns within a few milliseconds instead of after prefilling its text.
- `bonsai`: a damaged `tokenizer.bonsai` is rebuilt instead of hanging the first request forever.
- `bonsai`: speculation keeps working through long, repetitive dictations instead of giving up partway, with the same output.

## 0.3.0

### Changed

- `apple`: `apple_supports_language()` asks the on-device model whether it supports a language, replacing `apple_supported_languages()`. Codes the model lists under another name now match, like Whisper's "no" for Norwegian, which it lists as "nb".

## 0.2.0

### Added

- `bonsai`: `Bonsai::generate_streaming` hands the output to a callback as it is decoded. The callback can stop the run, which then ends with the new `StopReason::Stopped`.
- `bonsai`: `Bonsai::count_tokens` counts a text's tokens with the model's tokenizer.
- `bonsai`: `device()` names the GPU and its driver version (the macOS version on Metal), for telling when either changes.

### Fixed

- `bonsai`: on Intel graphics without cooperative matrices (Iris Xe), loading no longer crashes the process in Intel's shader compiler, output is no longer garbage that never ends, and prefill no longer resets the GPU (`ERROR_DEVICE_LOST`).
- `bonsai`: on Intel graphics, prefill is up to 4 times faster and speculation no longer slows decoding.

## 0.1.1

### Added

- `apple`: `apple_supported_languages()` lists the base language codes the on-device model supports.

## 0.1.0

### Added

- `apple`: Apple's on-device Foundation Models, moved from Glimpse Speech's `cleanup` module (2.0.6) with the same API. Glimpse Speech no longer has the `cleanup-apple` feature.
- `bonsai`: Ternary Bonsai 2 (2B and 4B), Metal on Apple Silicon and Vulkan on Windows: cached system prompt states (also saved for the next launch), prompt-lookup speculation, LoRA adapters, idle release and cancellation. Output matches PrismML's MLX runtime on the golden prompts.
