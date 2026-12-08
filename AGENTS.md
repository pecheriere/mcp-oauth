# AGENTS.md

`mcp-oauth` is a Rust library crate (OAuth 2.1 layer for MCP servers, compatible with Claude.ai), published on crates.io. It is not a binary: consumers call `build_oauth_router_with_stores()`. `build_oauth_router` is deprecated since 0.2.0.

## Tracking work: beads

Work in this repository is tracked with [beads](https://github.com/gastownhall/beads) (`bd`), prefix `mo-`, not GitHub issues. Pull requests name the bead they deliver. GitHub issues stay open for outside reports: each one is triaged into a bead, which links it.

- `bd prime` loads the workflow; `bd ready` lists work with no blockers.
- Create a bead before starting work, claim it (`bd update <id> --claim`) and close it when the change merges.
- No markdown TODO lists: tasks are beads.

The database runs as a local Dolt server that `bd` starts on demand. Its data lives in `.beads/` in the main checkout and is never committed: worktrees use the main checkout's database.

## Build and checks

CI (`.github/workflows/ci.yml` and `zizmor.yml`) runs these, and every one must pass:

```bash
cargo fmt --all --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --locked --all-features --no-deps
cargo deny --all-features --locked check
python3 -I .github/scripts/crate_age.py --base main
uvx zizmor@1.31.1 .   # when a workflow or the Dependabot config changes
```

When `.github/scripts` changes, CI also runs `ruff check .github/scripts`, `ruff format --check .github/scripts` (ruff pinned in `.github/requirements-lint.txt`) and `python3 -I -m unittest discover -s .github/scripts -p 'test_*.py'`.

The toolchain is pinned in `rust-toolchain.toml`. The lints (`unsafe_code = "forbid"`, clippy `unwrap_used` and `expect_used` denied) live in `Cargo.toml`.

## Design constraints

- Storage goes through the `TokenStore`, `ClientStore` and `PasskeyStore` traits (`src/store/mod.rs`); the JSON-file implementations are in `src/store/json_file.rs`. New storage operations are trait methods, not methods on structs.
- State types (`AuthCode`, `AccessTokenEntry`, `RefreshTokenEntry`, `RegisteredClient`) are `#[non_exhaustive]` with `new()` constructors.
- Transient WebAuthn state (registration and authentication sessions, auth session cookies) lives in memory on `OAuthServer`, not behind the storage traits.
- PKCE is S256 only; secrets are compared in constant time (`subtle`); requests are rate limited per IP (`governor`).

## Dependencies

- A crate version must have been published at least 7 days before it lands in `Cargo.lock`, except the oldest release that fixes a security advisory (RUSTSEC or GHSA), listed in `.github/crate-age-allow.toml` (see "Dependency age" in the README).
- GitHub Actions are pinned to the full commit SHA of a release at least 7 days old.

## Testing

Behaviour with logic gets tests, and a bug fix starts with a failing regression test. There is no coverage target.

- Store-level tests exercise the store traits; HTTP-level tests exercise the router. Tests live in the inline `mod tests` of the file they cover, where the shared helpers are (`src/lib.rs` for HTTP-level, `src/store/json_file.rs` for store-level). `src/lib.rs` is due to be split and its tests moved to their own files (bead `mo-wci`), so until then add to the existing module instead of starting a second set of helpers.
- Test behaviour at the public API: assert on observable outcomes (return values, HTTP status codes, state changes), not on which function was called.
- A test must be able to fail: if you cannot describe a realistic code change that would break it, delete it. No tautologies (asserting that a value you just constructed has the fields you set).
- Name tests for the scenario and outcome (`test_try_register_client_does_not_clobber_existing_id`, not `test_refresh_token_3`). A flow test (store, retrieve, reload, verify persisted) may assert each step of one behaviour; prefer it to several trivial tests.

### Design for testability

- **Inject dependencies via traits**: this is why the three store traits exist.
- **Accept time as a parameter** where deterministic behavior matters (e.g. `cleanup_expired_tokens(now: u64)`). Do not call `now_epoch()` deep inside a call chain if the caller could pass the value.
- **Prefer pure functions**: separate validation logic from I/O so it can be tested without a running server.
- **Atomic operations for check-then-act**: if a check and a mutation must happen together, make it a single trait method (e.g. `try_register_client`, `add_passkey_if_none`) to prevent TOCTOU races and make the atomicity testable.
- **Use `saturating_sub`** for all timestamp arithmetic: never bare subtraction on `u64` timestamps.

## Contributing

- Releases are cut by the maintainer from a `v*` tag on `main`; the release workflow publishes to crates.io through trusted publishing.
- All public items should have doc comments.
