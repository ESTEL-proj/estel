Golden rule 14 now creates branches with `git switch -c <branch> --no-track origin/main`, which writes nothing to `.git/config`, a file a sandboxed session cannot write; no change to the package.
