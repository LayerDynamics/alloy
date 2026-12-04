# Persistent macOS runner access policy

## Deployment status

**External prerequisite: open.** The workflow changes describe the required
boundary, but the organization runner-group settings, repository environment,
and protected-branch settings have not been recorded or verified. Do not add
the `alloy-persistent-trusted` label to a live runner, and do not treat the
persistent Mac checks as deployable, until an organization owner completes and
records every administrative step below.

The security invariant is that a persistent Mac accepts jobs only from the
three reviewed workflow files at `refs/heads/main`. Pull-request refs, feature
branches, tags, and workflow dispatches from any other ref must be rejected by
GitHub before a job is assigned to the host. A repository collaborator must not
be able to bypass that rule by adding labels or another workflow in a pull
request.

## Administrative setup

An organization owner and repository administrator must perform these steps in
GitHub, outside the repository checkout:

1. Protect `main`. Require changes through pull requests and required status
   checks, disallow force pushes and deletion, and do not permit an actor that
   can dispatch Actions to bypass the protection rule.
2. In **Organization settings → Actions → Runner groups**, create
   `alloy-persistent-macos`. Give it access only to the `Metallurgy-io/alloy`
   repository. Because this repository is public, enable public-repository
   access only for this selected repository; do not grant all-repository
   access.
3. Restrict the group to selected workflows and enter these exact branch-pinned
   references:

   - `Metallurgy-io/alloy/.github/workflows/ci.yaml@refs/heads/main`
   - `Metallurgy-io/alloy/.github/workflows/approval-storage-evidence.yaml@refs/heads/main`
   - `Metallurgy-io/alloy/.github/workflows/m3-native-observations.yaml@refs/heads/main`

   The GitHub plan and runner-group UI must accept the `@refs/heads/main`
   qualifier. A path-only allowlist is insufficient because it would admit a
   feature-branch or pull-request revision of the same workflow. If selected
   workflow restrictions or branch qualifiers are unavailable, stop and use a
   single-job ephemeral Mac instead of registering the persistent host.
4. Create the repository environment `persistent-macos`. Configure its
   deployment branch policy for protected branches only, prevent administrator
   bypass, and add a trusted required reviewer for manually dispatched jobs.
   Store no credentials, tokens, or other secrets in this environment.
5. Reimage the existing Mac and rotate any host-readable credentials or
   sensitive material that was present during earlier pull-request jobs.
   Unregister every repository-scoped runner on that host. Register one
   organization-scoped runner directly in `alloy-persistent-macos`, add the
   custom label `alloy-persistent-trusted`, and ensure it is not a member of a
   broader runner group.
6. Keep only one runner service per physical Mac. The repository lease remains
   process-cleanup protection for trusted jobs; it is not the access-control
   boundary.

The environment and unique label appear on every persistent job. The
runner-group workflow allowlist is the independent administrative control that
prevents a pull request from creating or retargeting a job to the host.

## Required administrative evidence

Capture sanitized JSON from an authenticated organization-owner session and
attach it to the remediation record. Replace `GROUP_ID` with the ID returned by
the first request:

```sh
gh api /orgs/Metallurgy-io/actions/runner-groups
gh api /orgs/Metallurgy-io/actions/runner-groups/GROUP_ID/repositories
gh api /orgs/Metallurgy-io/actions/runner-groups/GROUP_ID/selected-workflows
gh api /orgs/Metallurgy-io/actions/runner-groups/GROUP_ID/runners
gh api /repos/Metallurgy-io/alloy/environments/persistent-macos
gh api /repos/Metallurgy-io/alloy/branches/main/protection
```

The record must show the selected repository, all three branch-pinned workflow
references, the environment's protected-branch rule and reviewer, protected
`main`, and only the reimaged runner with the custom label. Screenshots may
supplement the JSON but do not replace it. Do not include registration tokens,
runner credentials, environment secrets, or other authentication material.

## Validation lanes and coverage

| Lane | Revision and isolation | Required coverage | Deliberately excluded |
| --- | --- | --- | --- |
| `mac-pr-native-isolated` | Exact pull-request head on a fresh GitHub-hosted `macos-15` VM | CLI/monitor tests, formatting, workspace check and Clippy, serial all-target tests, doctests, parallel native package and harness tests, strict rustdoc | Persistent credentials, host mounts, cross-run writable caches, installed Homebrew acceptance, pinned 4B/14B model files |
| `mac-core` | Protected `main` SHA on the persistent Mac | Approval/storage gates, full native workspace, CLI, builtin and plugin acceptance | None of the real-model-only integration checks |
| `mac-installed-and-real-model` | Protected `main` SHA on the persistent Mac | Mounted 4B/14B artifacts, real stream/restart/tool-loop tests, M9 unified-memory acceptance, installed Homebrew CPU/Metal checks | Pull-request revisions |
| `M3 native observations` | Manually dispatched protected `main` workflow on the persistent Mac | Hardware- and model-profile-dependent numerical, behavioral and qualification matrix | Pull-request revisions and hosted runners without the pinned model inventory |

The hosted PR job does not use `actions/cache`, setup-node caching, `/Volumes`,
or the persistent lease. It checks `uname -m` and fails unless the selected
hosted image is Apple Silicon. The full serial workspace invocation includes
MLX FFI, Qwen3 and engine tests, while real model artifacts and machine-specific
memory behavior remain trusted-main acceptance because those assets are not
present on the isolated runner.

Both `mac-metal` and `approval-storage-macos-arm64` are fail-closed aggregates.
For a pull request they require the hosted native job to succeed and both
persistent jobs to be skipped. For protected `main` they require the relevant
persistent jobs to succeed and the PR job to be skipped. Failure, cancellation,
missing evidence, an unexpected skip, or a workflow dispatch from another ref
cannot produce a successful aggregate.

## Evidence still required before closure

The following are observed-run evidence, not static source checks. Keep every
row open until its run URL and artifacts are attached to the remediation
record.

| Evidence | Acceptance condition | Status |
| --- | --- | --- |
| Administrative restriction | API output proves the runner group, workflow pins, environment and branch protection match this policy | Pending |
| Benign pull request | `mac-pr-native-isolated` runs the exact head on `macos-15`, uploads identity/log evidence, passes real native suites, and persistent jobs remain skipped | Pending |
| Failure propagation | A controlled failing native assertion makes the hosted job and both required Mac aggregates fail; cancellation and removed evidence do not pass | Pending |
| Protected-main acceptance | A reviewed `main` run executes both persistent CI shards on the reimaged grouped runner and retains native/real-model evidence | Pending |
| Manual dispatch restriction | Dispatch from `main` reaches the persistent runner after approval, while a non-`main` dispatch cannot acquire it | Pending |

Repository source and invariant tests are the proposed configuration and
static checks. They do not establish GitHub plan support, applied organization
settings, runner reimaging, or observed execution. Those facts require the
administrative and run records above.


## Pinned host supervision

Persistent job shells use system Python in isolated mode and release /Library/AlloyCI/releases/98da78d31311024191fac8e02751f2bfd3a5457a/. Lease and process-inspection sources come from that reviewed commit. The entry point checks SHA-256 hashes before loading them.

Root-owned release files and parent directories must prevent replacement by the runner account. Administrator installation is pending. Keep the runner stopped until ownership, permissions, manifest verification and a controlled main-workflow admission check pass.

Runner runtime is now /Users/ryanoboyle/.codex/ci/alloy-runner. The external launch configuration starts the pinned bootstrap. Checkout service-management scripts must not manage the migrated service.

Admission evidence does not establish host recovery. Reimage the previously exposed macOS host and rotate or revoke credentials accessible to its runner account before closing the finding.
