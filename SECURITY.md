# Security

This repository is a local research prototype, not a production receipt
processing system.

## Reporting

Do not open a public issue containing credentials, private receipt images,
personal data, or a reproducible exploit involving a deployed service. Report
security concerns privately through GitHub's security-advisory workflow or by
contacting the repository owner.

## Data and deployment guidance

- Do not commit API keys, receipt documents, customer identifiers, or
  environment files.
- Treat all extracted amounts as untrusted model output; retain human review
  before financial use.
- Run dependency and malware checks before redistributing model artifacts.
- Review dataset and model licenses before commercial use or redistribution.
