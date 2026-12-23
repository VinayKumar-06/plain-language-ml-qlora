# Contributing to Plain-language ML Tutor

Start with a small change and one reproducible example. Use synthetic teaching records. Keep concepts separate across train, validation and test.

## Check your changes

After following the [setup guide](README.md), run the following from the project root.

```sh
make lint
make test
```

Document any skipped hardware checks. Report split counts separately from model scores.

Open a pull request with the expected result, actual result, commands run and any checks you skipped. Remove private information from logs and screenshots. See [security reporting](SECURITY.md).
