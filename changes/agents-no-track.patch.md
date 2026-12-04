Golden rule 14 creates a branch with `git switch -c <branch> --no-track origin/main`, which leaves `.git/config` unchanged, since a sandboxed session cannot write it; no change to the package.
