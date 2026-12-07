# Arabic pretraining corpus — data card
- UTC build time: 2026-12-05T23:40:45Z
- preset: `t4` | tokenizer: 32,768 | tokenizer SHA-256: `b6bba6319000c96c…`
- manifest: [`../artifacts/manifest.json`](../artifacts/manifest.json) | run summary: [`../artifacts/RUN_SUMMARY.json`](../artifacts/RUN_SUMMARY.json)

## Sources
| name | repository | config | collection share | license |
|---|---|---|---|---|
| wikipedia_ar | `wikimedia/wikipedia` | `20231101.ar` | 7.9% | CC BY-SA 3.0 + GFDL |
| fineweb2_arb | `HuggingFaceFW/fineweb-2` | `arb_Arab` | 65.8% | ODC-By 1.0 + شروط Common Crawl |
| hplt2_ara | `HPLT/HPLT2.0_cleaned` | `ara_Arab` | 26.3% | CC0 للتجميع + شروط Common Crawl |

## Processing
- Cleaning: NFKC, invisible chars/tags/URLs removed, PII masked, boilerplate lines removed, paragraphs preserved.
- Filters: {"strip_tatweel": true, "strip_diacritics": false, "scrub_pii": true, "drop_boilerplate_lines": true, "min_chars": 300, "max_chars": 200000, "min_words": 50, "min_arabic_letters": 150, "min_arabic_alpha_ratio": 0.7, "min_arabic_char_ratio": 0.45, "max_persian_urdu_ratio": 0.03, "min_language_score": 0.0, "min_mean_word_len": 2.5, "max_mean_word_len": 10.0, "max_symbol_word_ratio": 0.1, "max_bullet_line_ratio": 0.9, "max_ellipsis_line_ratio": 0.3, "min_line_punct_ratio": 0.1, "min_stopword_hits": 3, "max_dup_line_ratio": 0.3, "max_dup_line_char_ratio": 0.3, "top_ngram_limits": [[2, 0.2], [3, 0.18], [4, 0.16]], "dup_ngram_limits": [[5, 0.15], [7, 0.12], [10, 0.1]]}
- Dedup: exact in-source + MinHash-LSH (14×8, shingle=5) across sources.
- Split: deterministic from text hash (val=1.3333%, test=1.3333%).

## Token statistics
| split   | source       |   docs |   M_tokens |   shards |   bytes_per_token |
|:--------|:-------------|-------:|-----------:|---------:|------------------:|
| train   | fineweb2_arb | 491432 |     333.11 |        4 |             7.447 |
| train   | hplt2_ara    | 179757 |     142.73 |        2 |             6.964 |
| train   | wikipedia_ar | 117248 |      42.75 |        1 |             7.025 |
| val     | fineweb2_arb |   6692 |       4.44 |        1 |             7.476 |
| val     | hplt2_ara    |   2434 |       2.01 |        1 |             6.952 |
| val     | wikipedia_ar |   1600 |       0.54 |        1 |             6.97  |
| test    | fineweb2_arb |   6893 |       4.7  |        1 |             7.447 |
| test    | hplt2_ara    |   2434 |       1.84 |        1 |             6.992 |
| test    | wikipedia_ar |   1614 |       0.64 |        1 |             7.033 |

## Known limitations
- Rule-based filters may reject poetry/tables/some dialects and may keep some noise.
- Web data contains biases, offensive content, and residual personal data.
- Check each source license and Common Crawl terms before commercial use or redistribution.
