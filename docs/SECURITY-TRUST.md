# Security and trust evidence

This page is an evidence index, not a certification. The evidence does not prove the project is vulnerability-free, does not establish a SLSA level, and does not imply OpenSSF affiliation or endorsement. Tool output describes observed posture; it is not proof of compromise or absence of compromise.

- [Security policy](../SECURITY.md), [threat model](../THREAT_MODEL.md) and [authorized-use boundary](../AUTHORIZED_USE.md)
- [Contribution process](../CONTRIBUTING.md), [governance](../GOVERNANCE.md), [maintainers](../MAINTAINERS.md) and [support](../SUPPORT.md)
- CI tests fail-closed verdict contracts without requiring optional ML backends and builds the distribution.
- CodeQL, dependency review, Dependabot and OpenSSF Scorecard are configured in `.github/`.
- Third-party actions are pinned to immutable commit SHAs with version comments.

Live OpenSSF Scorecard results for the default branch are published on the [official Scorecard viewer](https://scorecard.dev/viewer/?uri=github.com/gexiro-global/llm-security-gates). Automated Scorecard output is point-in-time posture evidence, not a certification. OpenSSF Best Practices Passing status is recorded at [project #18531](https://www.bestpractices.dev/projects/18531). `.bestpractices.json` contains earlier OSPS Baseline automation drafts only; it is not an OSPS Baseline claim.
