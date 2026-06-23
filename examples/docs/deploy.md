# Deploy

Staging deploys run on push to `develop`. Production is manual via GitHub Actions workflow `release.yml`.

Rollback: revert the merge commit and re-run deploy — migrations are backward compatible within one version.
