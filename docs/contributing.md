# Contributing

Welcome. If you want to learn and build a transformer in pure C, this is the right project.

We do not use big frameworks, libraries, or automatic code generation for the C implementation, so the contribution rules are strict.

## AI and LLM Rule

- **Under Review:**

## Memory Discipline

Free every allocation you create. If you change a code path, check that the matching cleanup path still owns the memory it should own.

## Working Style

- Keep changes small and local.
- Prefer explicit math and predictable control flow.
- Preserve the existing style of the C codebase.
- Update tests when behavior changes.

If you open a pull request, include the reasoning for changes in pull requests and verify that implementation matches derivations in [math.md](math.md).