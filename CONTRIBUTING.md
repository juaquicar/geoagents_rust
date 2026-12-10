# Contributing to geoagents_rust

Bug reports, fixes, new tools, tests and documentation are welcome.
Contributions are accepted under the terms in
[Licensing of contributions](#licensing-of-contributions).

## Development setup

```bash
git clone https://github.com/juaquicar/geoagents_rust.git
cd geoagents_rust
cp .env.example .env          # point it at a PostgreSQL + PostGIS database
cargo build
cargo test --workspace
```

The README covers the commands, the layout of the crates and how to run the
server.

## Pull requests

* one topic per pull request, branched from `main`
* `cargo test --workspace` passes and `cargo clippy --workspace` adds no warnings
* tests for new behaviour and for bugs you fix
* keep the behaviour in step with the Python version, or say why it differs
* never commit credentials, tokens or real customer data, not even in examples or tests

## Licensing of contributions

Juan Manuel Quijada holds the copyright on geoagents_rust and publishes it under the
[GNU Affero General Public License v3.0 or later](LICENSE). It is dual-licensed:
AGPL for everyone, and a commercial licence for those who cannot work under
the AGPL. So that he can keep offering both, contributions are accepted only
on these terms. By sending a contribution (a pull request, patch, code, tests,
documentation or data) you confirm that:

1. You wrote it yourself, or you otherwise have the right to submit it under
   these terms, and it does not include code you are not allowed to share.
2. You release it to everyone under AGPL-3.0-or-later, like the rest of
   geoagents_rust.
3. You also grant Juan Manuel Quijada a perpetual, worldwide, non-exclusive,
   royalty-free and irrevocable licence to use, copy, modify, sublicense and
   distribute your contribution under any other licence, open source or
   commercial, including MIT. This lets him change the project's licence or
   offer it under other terms in the future without asking every contributor
   again.
4. You keep the copyright on your contribution and may use it in any way you
   like.

If you do not agree with these terms, please do not send the contribution.

## Reporting bugs

Open an issue with the steps to reproduce, what you expected and what
happened. Security problems should not go in public issues: write to the
maintainer instead.
