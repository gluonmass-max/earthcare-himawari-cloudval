# Matchup inventory and verification

[MANIFEST_matchup.tsv](MANIFEST_matchup.tsv) lists 5,447 per-frame Parquet files totalling 2,174,533,209 bytes. The tab-separated columns are `file`, `bytes` and `sha256`. GitHub distributes the inventory. The Parquet files, raw observations and experiment outputs are separate from this code release.

If you have a copy of the matchup data, place the files directly in `data/matchup/`. Run this command from the repository root with Bash and GNU Coreutils. A matching file reports `OK`. A missing or changed file makes the check fail.

```bash
awk -F '\t' 'NR > 1 {print $3 "  data/matchup/" $1}' data/MANIFEST_matchup.tsv | sha256sum --check
```

To build matchup files from the source products, follow the [reproduction guide](../docs/REPRODUCE.md). Reprocessing with different product baselines or software versions can change the file contents.
