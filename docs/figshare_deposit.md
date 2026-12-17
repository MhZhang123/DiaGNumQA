# Figshare deposit checklist

The release will use a Figshare DOI for the complete reviewed repository
snapshot. This file records the fields that must be finalized before deposit.

## Required confirmation

- Deposit structure: one combined repository snapshot or separate dataset/code
  records.
- Figshare instance and base URL.
- Figshare API token with upload permission; use a temporary token and revoke
  it after deposit.
- Article type: dataset or figure set, depending on the chosen structure.
- License:
  - combined snapshot: CC BY 4.0 as the dataset-level license, with code stated
    as MIT in the description and repository files;
  - separate records: CC BY 4.0 for data and MIT for code.
- Authors: full names, affiliations, ORCIDs, and order.
- Corresponding contact email.
- Categories selected from the target Figshare instance.
- Funding statement.
- Related identifiers: GitHub repository, GitHub release, manuscript DOI if
  available.
- Visibility: open, restricted for review, or embargoed.

## Release asset

The Figshare snapshot should be created only after the GitHub tag `v1.0.0`
exists and all checksums, tests, and audits pass. The deposited archive must
match the release snapshot and the files listed in `checksums.sha256`.
