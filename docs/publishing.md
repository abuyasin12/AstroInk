# Publishing the source repository

Source code, datasets and model weights are separate releases. This repository includes
code, synthetic test fixtures, dataset descriptions and aggregate analyses. A reference
to a public dataset is not permission to redistribute its samples or trained weights.
Review the [data and model policy](data-and-model-policy.md) for each separate artifact.

## Public identity and Git history

Git publishes author and committer names, email addresses, sign-offs, messages, timestamps
and signatures. Deleting a file or changing `git config` does not remove older information.
If the private development history contains identifying information, publish a fresh source
snapshot in a new repository. Do not copy the development repository's `.git` directory,
import its branches or tags, or push its old history into the public repository.

The prepared public snapshot uses this project pseudonym in its own local Git configuration:

```bash
git config --local user.name "AsterInk contributors"
git config --local user.email "contributors@asterink.invalid"
```

The `.invalid` address is deliberately not a personal mailbox or a GitHub account address.
Contributors may use a public pseudonym while still truthfully certifying their contributions
under the DCO. Check author, committer and sign-off fields before each publication:

```bash
git log --all --format=fuller
```

Choose a hosting identity and project contact that you are comfortable making public.
Publishing from a personal GitHub account still links the project to that account, even
when commit metadata is anonymized. Signing commits with a personal key can also create a
link. GitHub profile details, ownership, issues and releases require their own review.

## Local files and third-party material

Keep credentials, SSH keys, private notes, contributed ink, raw datasets, training corpora,
caches and checkpoints outside source releases. `.gitignore` excludes common locations,
but it cannot protect an already tracked file or an attachment uploaded through a browser.
Example environment files are allowed and must contain placeholders only.

Before publishing, scan both files and Git history for secrets and identifying metadata.
Gitleaks can scan locally without uploading source code:

```bash
gitleaks dir . --redact=100
gitleaks git . --log-opts="--all --full-history" --redact=100
```

Include `LICENSE`, `NOTICE` and `LICENSES/` in source distributions. Original AsterInk code
uses PolyForm Noncommercial 1.0.0; the third-party portions listed in `NOTICE` retain
their own terms. PNG previews use Pillow, which is an optional training dependency.
Any bundled dependencies also need their own license notices.

Sharing this source snapshot does not constitute a legal clearance for separate datasets,
weights or externally hosted artifacts. Record their sources, consent and licenses in the
appropriate dataset and model cards before distributing them.
