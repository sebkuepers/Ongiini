# Helsinki-NLP/opus-mt-tc-bible-big-deu_eng_fra_por_spa-bnt

## System description

[opus-mt-tc-bible-big-deu_eng_fra_por_spa-bnt](https://huggingface.co/Helsinki-NLP/opus-mt-tc-bible-big-deu_eng_fra_por_spa-bnt) translates from German, English, French, Portuguese and Spanish into Bantu languages. The Language Technology Research Group at the University of Helsinki built it and released it on 2024-05-30 under Apache-2.0. It is an encoder-decoder transformer (6 + 6 layers, model dimension 1024, 240 million parameters). A token in front of the source text selects the target language.

This is a third-party run of the public checkpoint, revision `ad19d20784f2a0213872851d3d998590f4889e45`, with nothing trained or changed. The submitter, Jiachen Li (The University of Texas at Austin), is not affiliated with its developers.

## Training data and language coverage

The developers list both dialects as target languages (`ndo` and `kua`) but publish no score for either. Their [training manifest](https://object.pouta.csc.fi/Tatoeba-MT-models/deu+eng+fra+por+spa-bnt/opusTCv20230926max50+bt+jhubc_transformer-big_2024-05-30.yml) names this parallel data:

| Pair | Data | Sentence pairs |
|---|---|---|
| English → Oshindonga | Bible | 162,448 |
| German, French, Portuguese, Spanish → Oshindonga | Bible | 319,013 |
| English → Oshikwanyama | Tatoeba Challenge v2023-09-26 | 100,837 |

- **Oshindonga** was learned from Bible translations only.
- **Oshikwanyama** was learned from [one public file](https://object.pouta.csc.fi/Tatoeba-Challenge-v2023-09-26/eng-kua.tar). It holds 101,132 pairs from religious magazines (JW300) and 705 subtitle pairs (QED); 1,000 of them were held out for development. The QED part is mislabelled: GlotLID v3 identifies 676 of its 705 "Oshikwanyama" sides as German.
- **Test items:** the model was released before the benchmark existed. Three everyday sentences (ids 50, 131 and 149, for example "How are you today?") also occur in the Oshikwanyama file. Id 50 is in the blind split of the 600-item file; ids 50 and 149 are in the blind split of the older 423-item files. The Bible data was not searched.

## Inference conditions

- **Hardware and software:** one NVIDIA H200, float32, PyTorch 2.8.0, Transformers 4.57.1, one item at a time.
- **Decoding:** 4 beams, no sampling, at most 2.5 × source tokens + 20 new tokens, as in `scripts/run_mt_baseline.py`.
- **Input:** the whole item after the language token, `>>ndo<< ` or `>>kua<< `. As usual in Transformers, the punctuation normalisation of the original Marian pipeline is not applied; this mainly concerns the 52 items with a long dash.
- **Deviation from Appendix C:** a translation model takes no instructions, so there is no prompt. The template ids follow the project's MT baselines: `mt-zero-shot-marian-ndo` and `mt-zero-shot-marian-kua`.
- **Post-processing:** white space at both ends is removed. No output was retried or edited.

## Notes

**Expect low scores, above all for Oshindonga.** The references are not public, so there is no score here, and nobody who speaks the languages has read the output. Automatic checks show:

| 600 outputs per dialect | Oshindonga | Oshikwanyama |
|---|---|---|
| Identified as the requested dialect (GlotLID v3) | 590 | 522 |
| Empty / English copy | 0 / 0 | 0 / 0 |
| Derailed by the project's rule | 28 | 0 |
| German words or repetition loops | 0 | 67 |
| All digits kept, of 59 items with digits | 0 | 37 |

- **Meaning:** ten development items were translated back into English with `opus-mt-ng-en` and `opus-mt-kj-en`. None of the Oshindonga outputs kept the meaning; most read like Bible verses. Four of the Oshikwanyama outputs roughly kept it.
- **German in the Oshikwanyama file:** outputs such as "Ich ich ich" come mostly from sources with contractions ("I'm", "don't"). The mislabelled QED pairs are the likely cause.
- **Checks of the run:** with the same checkpoint and software, English to Tswana and Swahili on NTREX-128 scores chrF 0.476 and 0.617; the developers report 0.466 and 0.601. A second pass over 319 randomly chosen test outputs gave identical text.
- **Choice of the system:** it was chosen from three open models by their documentation and up to ten development items. No blind item was used.
- **AI help:** an AI assistant (Claude Code, Anthropic) wrote the scripts, ran the model and the checks, and drafted this card.
