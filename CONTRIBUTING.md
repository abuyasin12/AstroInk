# Contributing to AsterInk

Thank you for helping. This project only works if everyone can trust where its code and data
come from, so please read the two rules below before anything else.

## The two rules

1. **Clean room.** Only contribute code you wrote yourself or code under a compatible open
   license (with attribution). Never copy, port or translate code, thresholds or template data
   from closed or unclear sources. See [docs/clean-room.md](docs/clean-room.md).
2. **Known data provenance.** Every handwriting sample needs a documented source, consent and
   license. See [docs/data-and-model-policy.md](docs/data-and-model-policy.md).

## Developer Certificate of Origin (DCO)

Every commit must be signed off, certifying the [Developer Certificate of Origin 1.1](https://developercertificate.org/):

```bash
git commit -s -m "Add MathML writer for msubsup"
```

This adds `Signed-off-by: Your Name <you@example.com>` to the commit message.
Your public name may be a pseudonym, but the sign-off must truthfully certify your contribution.
Names, email addresses and sign-offs remain public in Git history. See the
[publishing guide](docs/publishing.md) before sharing identifying metadata.

## Development

```bash
npm install
npm test           # node:test, runs TypeScript directly (Node >= 22.18)
npm run typecheck  # strict TypeScript, no emit
npm run build      # compiles to dist/
```

Guidelines:

- TypeScript with erasable syntax only (no enums, namespaces or parameter properties), so the
  source runs directly in Node.
- Small, pure functions with named inputs and outputs. No global state.
- Every behaviour change comes with a test. Bugs come with a regression test first.
- Never mutate caller input. Never drop data silently: unknown input becomes a visible
  `unknown` node or a named error.
- Code, comments, commits and docs in English. Issues and discussions in Dutch are welcome.

## Contributing handwriting

Use the "Recognition error" issue template to share an example, or (once available) the
collection tool. By attaching ink you confirm that you wrote it yourself and that it may be
published under **CC BY 4.0**. Do not submit handwriting of others, and do not submit
handwriting of minors.

## Pull requests

- Keep PRs focused; one topic per PR.
- Fill in the PR checklist (tests, clean-room confirmation, DCO).
- CI must pass: typecheck and tests on supported Node versions.

## Conduct

This project follows the [Code of Conduct](CODE_OF_CONDUCT.md).
