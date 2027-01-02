# Helsinki-NLP/opus-mt-en-ng+en-kj

## System description

A dialect-routed, frozen-weight OPUS-MT baseline submitted by Anas Bedraoui (The University of Texas Rio Grande Valley). It uses the two public, Apache-2.0-licensed Helsinki-NLP Marian/Transformer-align checkpoints, one for each dialect. The route is fixed solely by the requested target dialect, not by any sentence, evaluation tag, split, or reference. No fine-tuning, post-editing, reranking, reference access, or paid API.

| Dialect | Checkpoint (Hugging Face) | Revision |
|---|---|---|
| Oshindonga (ng) | [opus-mt-en-ng](https://huggingface.co/Helsinki-NLP/opus-mt-en-ng) | `a89722f4320bfafaf756c5a57ebbc9a50b4829d2` |
| Oshikwanyama (kj) | [opus-mt-en-kj](https://huggingface.co/Helsinki-NLP/opus-mt-en-kj) | `3aecab68790d918a78886b790853ef10b644120d` |

The distinction from the existing `opus-mt-en-ng` transfer control in `scripts/run_mt_baseline.py` is deliberate dialect routing: the existing control repeats Ndonga output as Kwanyama, whereas this system runs the separate English-to-Kwanyama checkpoint. The Ndonga arm is a replication of the already documented direct-language baseline; the new arm is a direct-language Kwanyama counterpart. This makes it possible for the benchmark owners to compare direct vs transfer baselines without confusing model-produced dialect differences with the use of a shared target tag.

## Training data and language coverage

The model cards explicitly list English→Ndonga and English→Kwanyama respectively, both trained on OPUS with normalization and SentencePiece; their reported JW300 test-set results are from a different domain and are not benchmark scores here. The exact training-set overlap with the public English sources is unknown; we did not train or tune on either split, access references, or claim contamination is impossible. The original checkpoints are from January 2020; colloquial Namibian conversations, code-switching, numeric information, and institutional expressions may be difficult. No native-speaker validation is claimed. See [Tiedemann et al., *Democratizing neural machine translation with OPUS-MT*](https://doi.org/10.1007/s10579-023-09704-w).

## Inference conditions

- Input: `data/oshiwambo_eval_v3.tsv` SHA-256 `5d7bd63f28ef742f227e438805a72bb5333e6a6f9664f97f665664087106b96c`, upstream commit `d52f6f6351bf11b118e0e15654daad61accf604c`. All 600 items in each dialect, no rows discarded.
- CPU, 4 PyTorch threads, float32, Python 3.12, torch 2.6.0+cpu, transformers 4.51.3, sentencepiece 0.2.3, sacremoses 0.2.0.
- Direct MT input is the stripped English source (whole item), not an instruction prompt. The template ID is `mt-zero-shot-marian-dialect-routing`. We follow the upstream MT baseline's length-sorted batches of six, deterministic beam search (4 beams, no sampling), and generation budget `min(512, int(padded_input_tokens * 2.5) + 20)`. The output is decoded with special tokens omitted, stripped, and then sorted by ID. No output is regenerated based on quality or feedback.
- Model-file SHA-256: Ndonga `b2d8b5e5789c2b80b12eca39161f6de535ce7b29a2b89695e63724fd77f07ce0`; Kwanyama `dac953ccaab70f27efb2db7421c13d22a8c40d7f6e4712437d8891638c3f0619`.
- For reproduction, load each listed tokenizer/checkpoint with its pinned revision, set `torch.set_num_threads(4)`, `torch.set_num_interop_threads(1)`, `torch.use_deterministic_algorithms(True)`, use `eval()` and `torch.inference_mode()`; for each length-sorted batch run `tokenizer(texts, padding=True, return_tensors="pt")`, `model.generate(**enc, num_beams=4, do_sample=False, max_new_tokens=min(512, int(enc["input_ids"].shape[1]*2.5)+20))`, and `tokenizer.batch_decode(..., skip_special_tokens=True)`. The timestamps record the actual inference run. Route each input to its target-specific checkpoint; do not reuse the same result for both dialects.

## Quality checks

Both 600-row JSONL files pass the project's `eval_scoring.load_system_file`. All 1,200 individual JSON objects pass Draft 2020-12 schema validation with a local, explicit adjustment of the outdated ID maximum from 423 to 600 (as required by the v1.0 instructions). The upstream schema was not modified. Date-time formats, order, exact ID coverage, dialect, and system identifiers were checked. Inference took approximately 123 seconds per dialect, excluding model loading.

| Diagnostic (no references used) | Oshindonga | Oshikwanyama |
|---|---:|---:|
| Submitted / expected | 600 / 600 | 600 / 600 |
| Empty outputs | 0 | 0 |
| Exact English copies (normalized/case-insensitive) | 0 | 0 |
| Derailed (repository's heuristic) | 6 | 4 |
| Distinct output strings | 599 | 597 |
| Exact digit multisets among 59 digit-containing sources | 12 | 13 |

Only 1/600 paired items has identical normalized output across the two dialects. The digit diagnostic is surface-form only (numbers may correctly be written in words), not a semantic judgment. The low surface preservation is a useful warning for review of numeric and formal content. All outputs, including derailed cases, are retained. Automatic checks do not establish translation correctness; the private references and native-speaker assessment are needed for scoring.

Generated-file SHA-256: Oshindonga `fc01d4589d3f2f1dffe1d9a0f263065e4aee599438104d4bf472cd6255815056`, Oshikwanyama `a7a54f67135c2a0024f66a1c8032552de6ab3175a1fd3f6ae7834e154dd5bd98`.

**Disclosure:** OpenAI's coding assistant prepared the evaluation script, executed the inference and checked the submission format and surface diagnostics. The named checkpoints, not an assistant-generated translation, produced the submitted predictions. No affiliation with Helsinki-NLP is implied.
