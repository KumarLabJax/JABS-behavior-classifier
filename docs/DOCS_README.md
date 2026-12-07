# JABS Docs

This directory is the source for the online documentation site, built with Zensical. Files here are not included in the jabs-behavior-classifier package.

The one exception is the user guide. Its single source is `src/jabs/resources/docs/user_guide/`, which ships in the package for the in-app help viewer. `docs/user-guide/` is gitignored and is copied from the package by `dev/docs.sh` before each build, so edit the package copy, never `docs/user-guide/`.

To build or preview the site locally:

```bash
./dev/docs.sh build   # build into site/
./dev/docs.sh serve   # preview locally; rerun after editing the user guide
```
