# README update workflow

Use this process whenever `README.md` changes.

1. Read [README_TEMPLATE.md](README_TEMPLATE.md) and [ARTICLE_TEMPLATE.md](ARTICLE_TEMPLATE.md), and fetch the current base
   branch before editing.
2. When onboarding a new model, author a release article at
   `docs/articles/<YYYY-MM>-<model-slug>.md` following [ARTICLE_TEMPLATE.md](ARTICLE_TEMPLATE.md).
   Every model release article MUST include both a **Performance** section
   (standardized public benchmarks with exact-length replay, including the
   prefix-caching grouped row) and a **Deployment Guideline** section (setup,
   launch commands, and benchmark reproduction).
3. Add the new News bullet directly below `## News`. Keep every News bullet to
   **at most 2–3 lines** (`<= 3` source lines and `<= 320` visible characters,
   excluding link URLs): briefly state what is newly introduced and include doc
   URL(s) (such as `docs/articles/<YYYY-MM>-<model-slug>.md` or a deployment
   guide) to direct interested readers. Keep architecture breakdowns, flags, and
   detailed benchmark numbers in the linked docs rather than in News. Keep all
   previous bullets unchanged and in their existing order. Dates use `YYYY/MM`
   and News remains newest-first.
4. Update the performance matrix only when the result has a fixed workload,
   hardware, baseline, timing boundary, and provenance. Use speedup wording
   such as `1.5× faster`.
5. Link deployment details and installation instructions to their canonical
   documents. Avoid copying private paths, machine aliases, credentials, or
   raw runtime logs into README or PR text.
6. Run the preservation and article check from the repository root:

   ```bash
   python3 scripts/check_readme_update.py --base-ref origin/main
   ```

7. Review the rendered diff. Confirm that the new item is at the top of News,
   each News entry is at most 2–3 lines with working doc links, the old history
   is still present, every linked release article has Performance and Deployment
   sections, and the performance matrix and support matrix agree.

The `README Update` GitHub check runs this same command for every pull request
that changes `README.md`. A PR that drops or rewrites an old News bullet fails
the check until the history is restored. A deliberate rewrite (for example
consolidating entries) is accepted only when the same change adds a new
`<!-- news-rewrite-ack YYYY/MM: reason -->` comment line inside the News
section, so the rewrite is visible and attributable in the diff.
