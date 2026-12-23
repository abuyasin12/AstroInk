# Security policy

AsterInk processes untrusted input (ink from users, model files). Please report
vulnerabilities privately through **GitHub Security Advisories** ("Report a vulnerability" on
the Security tab), not in a public issue.

Relevant examples:

- input that crashes or hangs the recognizer despite the configured limits;
- output (LaTeX or MathML) that can inject markup or scripts when rendered;
- model files that can execute code or bypass validation when loaded.

We aim to respond within 14 days. Supported versions: the latest release.
