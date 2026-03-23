# Draft: Libavcodec Audio Input

## Requirements (confirmed)
- replace ffmpeg CLI decode with libavcodec/libavformat-based in-process decode
- keep engine core unchanged; audio preprocessing remains serial before decoder batching
- focus on which files must change and what each file will own

## Technical Decisions
- move audio decode out of `src/main.c` into a dedicated host-side module
- use libavformat for demux, libavcodec for decode, libswresample for mono 16 kHz float32 conversion
- keep output contract as `float *pcm` plus `int num_samples` so `engine_submit()` and `engine_transcribe()` stay unchanged

## Research Findings
- `src/main.c`: owns `decode_audio_with_ffmpeg()` and all `load_audio_file()` call sites
- `Makefile`: has no FFmpeg headers or link flags today
- `README.md`: documents ffmpeg-based conversion flow that becomes outdated after in-process decode lands

## Open Questions
- none for file-scope planning

## Scope Boundaries
- INCLUDE: build wiring, host audio decode module, CLI loader integration, docs update
- EXCLUDE: CUDA kernels, encoder/decoder math, scheduler/KV logic
