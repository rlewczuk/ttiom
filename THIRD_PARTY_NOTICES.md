# Third-party notices

ttiom copies some files from other projects and links against others. Each
section below names the component, the files taken from it, the upstream URL,
the commit and the changes, and the license that applies. Copied files also
name their source and commit in a header comment.

## tt-metal

https://github.com/tenstorrent/tt-metal

- `.clang-format` is copied from tt-metal's `.clang-format` at commit
  `962a1f71e69d4c9a67947f5932b4158a9bc6c134`. Its content is unchanged; only a
  comment line naming the source and the commit is added at the top.
- TT-Metalium and TTNN, the libraries ttiom builds against, are linked, not
  vendored: ttiom uses the installed tt-metal packages, and no tt-metal source
  is committed to this repository.

tt-metal is licensed under the Apache License 2.0. This repository's `LICENSE`
contains the applicable Apache 2.0 text. tt-metal's `NOTICE` carries this
attribution:

> tt-metal
> Copyright 2026 Tenstorrent USA, Inc.
