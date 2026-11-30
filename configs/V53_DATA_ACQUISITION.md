# V5.3 dataset acquisition and integrity

All ten raw files required by the seven real-data loaders were downloaded and verified against the preserved `dataset_checksums_sha256.json`. Every file matched both its expected byte count and SHA-256 digest. The detailed record is `v53_acquired_data_manifest.json`. Raw datasets are kept outside the repository at `../real_data` and are not redistributed in the code package.

## Reproduce acquisition

```bash
python scripts/download_v53_data.py --data-dir ../real_data \
  --manifest configs/v53_acquired_data_manifest.json
```

For existing files, use `--verify-only`. A mismatched file fails validation rather than silently replacing or accepting a different data version. Use `--datasets mind ml-1m jester kuairec` for only the four real-data holdout families.

| Dataset | Source used | Required files verified |
|---|---|---:|
| MovieLens 1M | GroupLens official archive | ratings.dat, users.dat |
| MIND small train | Recommenders team's current Hugging Face mirror | behaviors.tsv, news.tsv |
| Jester | UC Berkeley official archive | jester-data-1.xls |
| KuaiRec | Supplied repository's pinned Hugging Face mirror | small_matrix.csv |
| Last.fm HetRec | GroupLens official archive | user_artists.dat, user_taggedartists-timestamps.dat |
| Amazon Reviews 2023 | McAuley Lab official rating-only 5-core files | Video_Games.csv.gz, Musical_Instruments.csv.gz |

The MIND Azure URL in the older downloader returned HTTP 409. The replacement URL is documented by the [Recommenders project's current loader](https://github.com/recommenders-team/recommenders/blob/main/recommenders/datasets/mind.py): `https://huggingface.co/datasets/Recommenders/MIND/resolve/main/MINDsmall_train.zip`. Its extracted files exactly match the original experiment hashes. No data version was changed.

Jester's legacy Excel format requires `xlrd`; version 2.0.1 was available during this acquisition.

## MIND history chronology check

The exact-hash MIND training behaviors file contains 156,965 impressions and 50,000 users, spanning November 9 through November 14, 2019. There are **zero users with more than one distinct history value**. The loader's history-length filter retains 19,302 users.

The original [MIND paper](https://aclanthology.org/2020.acl-main.331.pdf), Section 3.1, page 3600, explains that training impressions are drawn from the fifth week and their histories are constructed from the preceding four weeks. This dataset contract and the constant per-user histories support initialization from a common pre-window history pool. A user's late first appearance in the impression stream does not imply that their supplied history contains in-stream outcomes.

The raw history field contains ordered article IDs without individual click timestamps. The audit therefore relies on the documented dataset construction for the temporal boundary; it does not claim to have independently timestamp-verified every history click. The quantitative check and source are recorded in `v53_mind_history_audit.json`.
