# README template

Use the repository `README.md` as the rendered project page. This file is the
stable editing template and defines the order of its sections.

```markdown
# BatchGen

## News

- **YYYY/MM — <New model, feature, or release>.**
  One concise sentence stating what is newly introduced (at most 2–3 lines total).
  See the [release article](docs/articles/YYYY-MM-example.md) and [deployment guide](docs/deploy-example.md).
- **YYYY/MM — Previous entry.** Preserve every existing entry below the new one.

## What is BatchGen?

One paragraph describing the product and its primary users.

## Selected results

Explain the measurement boundary, then keep directly comparable rows in the
performance matrix. Every number needs a workload, hardware, baseline, and
provenance link or commit.

## Supported models and hardware

Link to `docs/support-matrix.md` and summarize maturity without duplicating the
full matrix.

## Quick start

Installation, deployment, and one minimal batch request.

## Documentation

Link to the canonical guides instead of copying their procedures.

## Roadmap

Keep this short and current.
```

News is an append-only history. Add the newest dated bullet immediately below
`## News`; never replace or reorder older bullets. Keep every News bullet to
**at most 2–3 lines** (`<= 3` source lines and `<= 320` visible characters,
excluding link URLs): state only what is newly introduced and link to the docs
or release article for interested readers (leave architecture details, flags,
and full benchmark tables in the linked documents). Run the repository checker
before opening the PR.
