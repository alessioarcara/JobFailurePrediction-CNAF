#!/usr/bin/env bash
# Pubblica la pagina di progetto sul branch gh-pages: site/ diventa la radice del sito,
# con accanto la tesi (tesi.pdf), le slide della discussione (slide.pdf) e quelle del
# tirocinio (slides.html).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

worktree=$(mktemp -d)
trap 'git worktree remove --force "$worktree"' EXIT
git fetch -q origin gh-pages
git worktree add -q -B gh-pages "$worktree" origin/gh-pages

rm -rf "$worktree/img"
cp -r site/index.html site/img "$worktree/"
cp thesis/main.pdf "$worktree/tesi.pdf"
cp slides/slides.html "$worktree/slides.html"
cp slides/discussione_tesi.pdf "$worktree/slide.pdf"

git -C "$worktree" add -A
if git -C "$worktree" diff --cached --quiet; then
    echo "Il sito è già aggiornato."
else
    git -C "$worktree" commit -q -m "published project page"
    git -C "$worktree" push -q origin gh-pages
    echo "Pubblicato: https://alessioarcara.github.io/JobFailurePrediction-CNAF/"
fi
