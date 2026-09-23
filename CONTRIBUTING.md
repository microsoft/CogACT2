# Contributing to ManifoldVLA

Thank you for your interest in ManifoldVLA.

## Before contributing

- Open an issue before starting a substantial change.
- Do not include private datasets, credentials, model weights, checkpoints, or
  confidential information.
- Confirm that you have the right to contribute all submitted code and assets.
- Preserve third-party copyright and license notices.
- Keep physical-robot safety and controlled-laboratory assumptions explicit.

## Development

Create a Python 3.10 or newer environment and install the project:

```bash
pip install -e .
```

Run the existing CPU regression tests:

```bash
python -m unittest discover -s tests -v
```

Add focused tests for behavior changes. Avoid unrelated formatting or refactoring
in the same pull request.

## Pull requests

Describe the motivation, implementation, validation, compatibility impact, and
any changes to model, dataset, safety, privacy, or licensing assumptions.

Most contributions require agreement to a Contributor License Agreement (CLA).
The Microsoft CLA bot will provide instructions in the pull request when
applicable.

## Code of conduct

This project follows the [Microsoft Open Source Code of Conduct](CODE_OF_CONDUCT.md).

## Security

Follow [SECURITY.md](SECURITY.md) for vulnerability reports. Do not disclose
vulnerabilities in public issues or pull requests.
