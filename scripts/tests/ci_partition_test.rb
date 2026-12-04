require "minitest/autorun"
require "open3"
require "yaml"
require "tmpdir"
require "fileutils"

class CiPartitionTest < Minitest::Test
  def setup
    @workflow = YAML.load_file(File.expand_path("../../.github/workflows/ci.yaml", __dir__))
    @jobs = @workflow.fetch("jobs")
  end

  def commands(job)
    @jobs.fetch(job).fetch("steps").filter_map { |step| step["run"] }
      .join("\n").gsub(/\\\s*\n\s*/, " ").gsub(/\s+/, " ")
  end

  def test_linux_shards_keep_required_checks_and_candidate_evidence
    assert_equal %w[linux_foundation linux_repro linux_engine linux_core], @jobs.fetch("linux").fetch("needs")
    assert_equal "linux-arm64", @jobs.fetch("linux").fetch("name")
    foundation = commands("linux_foundation")
    %w[pins_check.sh bench/corpus/validate.sh bindgen_check.sh coverage_inventory.sh].each do |gate|
      assert_includes foundation, gate
    end
    assert_includes commands("linux_repro"), "bash scripts/repro_check.sh --test"
    engine = commands("linux_engine")
    ["cargo test --locked -p tool-registry --all-targets", "cargo test --locked -p tool-registry --doc",
     "cargo test --locked -p mlx-ffi --all-targets -- --test-threads=1",
     "cargo test --locked -p inference-infra --all-targets", "cargo test --locked -p qwen3 --all-targets",
     "cargo test --locked -p qwen3 --doc", "cargo test --locked -p llama3 --all-targets", "cargo test --locked -p llama3 --doc", "cargo check --locked -p engine --all-targets",
     "cargo test --locked -p engine --all-targets", "cargo test --locked -p engine --doc",
     'RUSTDOCFLAGS="-D warnings" cargo doc --locked -p engine --no-deps'].each { |gate| assert_includes engine, gate }
    core = commands("linux_core")
    ["cargo clippy --locked --workspace --all-targets -- -D warnings", "cargo test --locked -p harness-core --all-targets",
     "cargo test --locked -p harness-core --doc", "cargo test --locked -p alloyd --all-targets",
     "cargo test --locked -p alloyd --doc", "bash scripts/builtin_acceptance.sh", "bash scripts/plugin_acceptance.sh",
     'ALLOY_W5_CANDIDATE="${{ github.sha }}"', 'ALLOY_W4_CANDIDATE="${{ github.sha }}"'].each do |gate|
      assert_includes core, gate
    end
    assert_equal %w[w5-linux w4-linux], @jobs.fetch("linux_core").fetch("steps")
      .filter_map { |step| step.dig("with", "name")&.split("-${{")&.first }
    @jobs.fetch("linux_core").fetch("steps").select { |step| step.dig("with", "name") }.each do |upload|
      assert_equal "error", upload.fetch("with").fetch("if-no-files-found")
    end
  end

  def test_new_pr_revisions_do_not_cancel_active_mac_lease_holders
    approval = YAML.load_file(File.expand_path("../../.github/workflows/approval-storage-evidence.yaml", __dir__))
    [@workflow, approval].each do |workflow|
      assert_equal false, workflow.fetch("concurrency").fetch("cancel-in-progress")
    end
  end

  def test_pull_requests_keep_hosted_checks_without_persistent_runners
    source = File.read(File.expand_path("../../.github/workflows/ci.yaml", __dir__))
    assert_match(/^  pull_request:\s*$/, source)
    %w[cli linux_foundation linux_repro linux_engine linux_core].each do |job_name|
      job = @jobs.fetch(job_name)
      refute job.key?("if"), "#{job_name} unexpectedly excludes pull requests"
      refute_includes Array(job.fetch("runs-on")), "self-hosted"
    end
    %w[linux mac approval_storage_mac].each do |job_name|
      assert_equal "ubuntu-24.04", @jobs.fetch(job_name).fetch("runs-on")
    end

    native = @jobs.fetch("mac_pr_native")
    assert_equal "github.event_name == 'pull_request'", native.fetch("if")
    assert_equal "macos-15", native.fetch("runs-on")
    assert_equal "${{ github.event.pull_request.head.sha }}", native.fetch("env").fetch("CI_CANDIDATE")
    refute native.key?("environment")
    checkout = native.fetch("steps").find { |step| step["uses"] == "actions/checkout@v5" }.fetch("with")
    assert_equal "${{ github.event.pull_request.head.repo.full_name }}", checkout.fetch("repository")
    assert_equal "${{ env.CI_CANDIDATE }}", checkout.fetch("ref")
    assert_equal false, checkout.fetch("persist-credentials")
    node = native.fetch("steps").find { |step| step["uses"] == "actions/setup-node@v5" }
    refute node.fetch("with").key?("cache")
    refute native.fetch("steps").any? { |step| step["uses"]&.start_with?("actions/cache@") }
    refute_includes native.to_s, "/Volumes/"
    refute_includes native.to_s, "mac_locked_step.py"

    native_commands = commands("mac_pr_native")
    ['test "$(uname -m)" = arm64', 'test "$(git rev-parse HEAD)" = "$CI_CANDIDATE"',
     "python3 scripts/approval_storage_evidence.py", "--native-parallel-packages",
     "bash scripts/builtin_acceptance.sh", "bash scripts/plugin_acceptance.sh",
     "npm ci", "npm test"].each { |gate| assert_includes native_commands, gate }
    collector = native.fetch("steps").find { |step| step["id"] == "pr_native_collector" }
    assert_includes collector.fetch("run"), '--github-verdict-output "$GITHUB_OUTPUT"'
    verdict = native.fetch("steps").fetch(native.fetch("steps").index(collector) + 1)
    assert_equal "steps.pr_native_collector.outputs.tests_passed != 'true'", verdict.fetch("if")
    assert_equal "exit 1", verdict.fetch("run")
    upload = native.fetch("steps").find { |step| step["uses"] == "actions/upload-artifact@v6" }
    assert_equal "${{ always() }}", upload.fetch("if")
    assert_equal "error", upload.fetch("with").fetch("if-no-files-found")
  end

  def test_persistent_jobs_require_the_administrative_boundary
    approval = YAML.load_file(File.expand_path("../../.github/workflows/approval-storage-evidence.yaml", __dir__))
    observations = YAML.load_file(File.expand_path("../../.github/workflows/m3-native-observations.yaml", __dir__))
    jobs = [@jobs.fetch("mac_core"), @jobs.fetch("mac_integration"),
            approval.fetch("jobs").fetch("mac"), observations.fetch("jobs").fetch("observations")]
    jobs.each do |job|
      assert_equal "persistent-macos", job.fetch("environment")
      assert_equal ["self-hosted", "macOS", "arm64", "alloy-persistent-trusted"], job.fetch("runs-on")
    end

    policy = File.read(File.expand_path("../../docs/security/persistent-macos-runner-policy.md", __dir__))
    assert_includes policy, "**External prerequisite: open.**"
    ["ci.yaml", "approval-storage-evidence.yaml", "m3-native-observations.yaml"].each do |workflow|
      assert_includes policy, "Metallurgy-io/alloy/.github/workflows/#{workflow}@refs/heads/main"
    end
    assert_includes policy, "GitHub plan and runner-group UI must accept"
    assert_includes policy, "| Administrative restriction |"
    assert_includes policy, "| Pending |"
  end

  def test_mac_shards_keep_required_checks_and_aggregate_fails_closed
    assert_equal %w[mac_pr_native mac_core mac_integration], @jobs.fetch("mac").fetch("needs")
    assert_equal "mac-metal", @jobs.fetch("mac").fetch("name")
    core = commands("mac_core")
    ["python3 scripts/approval_storage_evidence.py", '--repo "$PWD" --expected-commit "$CI_CANDIDATE" --output "$evidence/results"',
     "--native-parallel-packages",
     "bash scripts/builtin_acceptance.sh", "bash scripts/plugin_acceptance.sh"].each { |gate| assert_includes core, gate }
    assert_equal 1, core.scan("python3 scripts/approval_storage_evidence.py").length
    refute_includes core, "--capture-only"
    assert_includes core, 'evidence="$RUNNER_TEMP/approval-storage-evidence-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT-macos"'
    approval = File.read(File.expand_path("../approval_storage_evidence.py", __dir__))
    [ '["cargo", "fmt", "--all", "--", "--check"]',
      '["cargo", "check", "--locked", "--workspace", "--all-targets"]',
      '["cargo", "clippy", "--locked", "--workspace", "--all-targets", "--", "-D", "warnings"]',
      '["cargo", "test", "--locked", "--workspace", "--all-targets", "--", "--test-threads=1"]',
      '["cargo", "test", "--locked", "--workspace", "--doc"]',
      '["cargo", "test", "--locked", "--workspace", "--exclude", "mlx-ffi", "--exclude", "harness-core", "--all-targets"]',
      '["cargo", "test", "--locked", "-p", "harness-core", "--all-targets"]',
      '["cargo", "doc", "--locked", "--workspace", "--no-deps"]',
      'env["RUSTDOCFLAGS"] = "-D warnings"',
      'destructive_effect_requires_bound_approval', 'oversized_tool_result_artifact_roundtrip',
      'approval_storage_boundary_duplicate_keys_fail_in_atomic_and_streaming_modes',
      'approval_storage_boundary_five_frozen_builtin_defaults_preserve_prompt_resolution',
      'freeze_manifest_matches_normative_record', 'frozen_vectors_are_reproduced_by_rust',
    ].each { |gate| assert_includes approval, gate }
    trusted_mac_condition = "github.event_name != 'pull_request' && github.ref == 'refs/heads/main'"
    mac_candidate = "${{ github.sha }}"
    %w[mac_core mac_integration].each do |shard|
      job = @jobs.fetch(shard)
      assert_equal trusted_mac_condition, job.fetch("if")
      assert_equal "persistent-macos", job.fetch("environment")
      assert_equal ["self-hosted", "macOS", "arm64", "alloy-persistent-trusted"], job.fetch("runs-on")
      assert_equal mac_candidate, job.fetch("env").fetch("CI_CANDIDATE")
      refute_includes job.to_s, "github.event.pull_request"
      checkout = job.fetch("steps").find { |step| step["uses"] == "actions/checkout@v5" }.fetch("with")
      assert_equal mac_candidate, checkout.fetch("ref")
      assert_equal 0, checkout.fetch("fetch-depth")
      assert_equal "recursive", checkout.fetch("submodules")
      assert_equal false, checkout.fetch("clean")
    end
    @jobs.fetch("mac_core").fetch("steps").select { |step| step.fetch("env", {}).keys.any? { |key| key.match?(/ALLOY_W[45]_CANDIDATE/) } }.each do |step|
      candidates = step.fetch("env").select { |key, _| key.match?(/ALLOY_W[45]_CANDIDATE/) }.values
      assert_equal [mac_candidate], candidates
      assert_includes step.fetch("run"), 'test "$(git rev-parse HEAD)" = "$CI_CANDIDATE"'
      assert_includes step.fetch("run"), '"$CI_CANDIDATE" "$CI_PR_HEAD"'
      refute_includes step.fetch("run"), '"$GITHUB_SHA"'
    end
    old_jobs = YAML.load_file(File.expand_path("../../.github/workflows/approval-storage-evidence.yaml", __dir__)).fetch("jobs")
    [@jobs.fetch("mac_core"), old_jobs.fetch("mac")].each do |job|
      steps = job.fetch("steps")
      collect = steps.index { |step| step["id"] == "approval_collector" }
      assert_includes steps.fetch(collect).fetch("run"), '--github-verdict-output "$GITHUB_OUTPUT"'
      verdict = steps.fetch(collect + 1)
      assert_equal "steps.approval_collector.outputs.tests_passed != 'true'", verdict.fetch("if")
      assert_equal "bash", verdict.fetch("shell")
      assert_equal "exit 1", verdict.fetch("run")
    end
    assert_equal "approval-storage-macos-standalone", old_jobs.fetch("mac").fetch("name")
    assert_equal trusted_mac_condition, old_jobs.fetch("mac").fetch("if")
    assert_equal "persistent-macos", old_jobs.fetch("mac").fetch("environment")
    assert_equal ["self-hosted", "macOS", "arm64", "alloy-persistent-trusted"], old_jobs.fetch("mac").fetch("runs-on")
    assert_equal mac_candidate, old_jobs.fetch("mac").fetch("env").fetch("APPROVAL_STORAGE_CANDIDATE")
    refute_includes old_jobs.fetch("mac").to_s, "github.event.pull_request"
    old_checkout = old_jobs.fetch("mac").fetch("steps").find { |step| step["uses"] == "actions/checkout@v5" }.fetch("with")
    assert_equal mac_candidate, old_checkout.fetch("ref")
    assert_equal 1, (@jobs.values + old_jobs.values).count { |job| job["name"] == "approval-storage-macos-arm64" }
    assert_equal %w[mac_pr_native mac_core], @jobs.fetch("approval_storage_mac").fetch("needs")
    assert_equal "${{ always() }}", @jobs.fetch("approval_storage_mac").fetch("if")
    approval_upload = @jobs.fetch("mac_core").fetch("steps").find { |step| step.dig("with", "name")&.start_with?("approval-storage-macos-") }
    assert_equal "${{ always() }}", approval_upload.fetch("if")
    assert_includes approval_upload.fetch("with").fetch("path"), "${{ runner.temp }}/approval-storage-evidence-"
    assert_equal 30, approval_upload.fetch("with").fetch("retention-days")
    core_steps = @jobs.fetch("mac_core").fetch("steps")
    initialized = core_steps.index { |step| step["name"] == "Initialize approval/storage evidence" }
    host_lock = core_steps.index { |step| step["name"] == "Host lock regression" }
    assert_operator initialized, :<, host_lock
    assert_equal "bash", core_steps.fetch(initialized).fetch("shell")
    Dir.mktmpdir do |runner_temp|
      environment = {
        "RUNNER_TEMP" => runner_temp,
        "GITHUB_RUN_ID" => "12345",
        "GITHUB_RUN_ATTEMPT" => "2",
        "CI_CANDIDATE" => "a" * 40,
        "GITHUB_SERVER_URL" => "https://github.com",
        "GITHUB_REPOSITORY" => "Metallurgy-io/alloy"
      }
      _out, err, status = Open3.capture3(environment, "bash", "-c", core_steps.fetch(initialized).fetch("run"))
      assert status.success?, err
      evidence = File.join(runner_temp, "approval-storage-evidence-12345-2-macos", "workflow.txt")
      assert File.file?(evidence), "early approval/storage provenance was not written"
      assert_includes File.read(evidence), "candidate=#{environment.fetch('CI_CANDIDATE')}"
    end
    collector = File.read(File.expand_path("../plugin_acceptance.sh", __dir__))
    assert_includes collector, "gate all-targets cargo test --locked -p harness-core --all-targets"
    assert_includes collector, "gate doctests cargo test --locked -p harness-core --doc"
    integration = commands("mac_integration")
    %w[qwen3_end_to_end_stream.sh session_restart_real_model.sh large_model_acceptance.sh scripts/homebrew/ci.mjs].each do |gate|
      assert_includes integration, gate
    end
    assert_includes integration, "npm ci"
    %w[mac_core mac_integration].each do |shard|
      assert_equal "/usr/bin/python3 -I -B /Library/AlloyCI/releases/98da78d31311024191fac8e02751f2bfd3a5457a/mac_locked_step.py --verify-clean-failure {0}", @jobs.fetch(shard).dig("defaults", "run", "shell")
    end
    @jobs.fetch("mac_core").fetch("steps").select { |step| step["name"]&.match?(/^W[45] /) }.each do |step|
      assert_equal "${{ !cancelled() && steps.clean_source.outcome == 'success' }}", step.fetch("if")
    end
    standalone = old_jobs.fetch("mac").fetch("steps").find { |step| step["id"] == "approval_collector" }
    assert_includes standalone.fetch("run"), "mac_locked_step.py --verify-clean-failure -- bash"
    observations = YAML.load_file(File.expand_path("../../.github/workflows/m3-native-observations.yaml", __dir__))
    observations_job = observations.fetch("jobs").fetch("observations")
    assert_equal "github.ref == 'refs/heads/main'", observations_job.fetch("if")
    assert_equal "persistent-macos", observations_job.fetch("environment")
    assert_equal ["self-hosted", "macOS", "arm64", "alloy-persistent-trusted"], observations_job.fetch("runs-on")
    native = observations_job.fetch("steps").find { |step| step["name"] == "Run native numerical and behavioral fixtures" }
    assert_equal "/usr/bin/python3 -I -B /Library/AlloyCI/releases/98da78d31311024191fac8e02751f2bfd3a5457a/mac_locked_step.py --verify-clean-failure {0}", native.fetch("shell")
    cleanup = @jobs.fetch("mac_integration").fetch("steps").find { |step| step["name"] == "Clean this run's owned Homebrew resources" }
    assert_equal "/usr/bin/python3 -I -B /Library/AlloyCI/releases/98da78d31311024191fac8e02751f2bfd3a5457a/mac_locked_step.py --cleanup {0}", cleanup.fetch("shell")
    assert_equal "exec node scripts/homebrew/ci.mjs --cleanup-owned", cleanup.fetch("run")
    @jobs.fetch("mac_core").fetch("steps").select { |step| step.dig("with", "name") }.each do |upload|
      assert_equal "error", upload.fetch("with").fetch("if-no-files-found")
    end
    %w[linux].each do |aggregate|
      job = @jobs.fetch(aggregate)
      assert_includes job.fetch("if"), "always()"
      job.fetch("needs").each { |needed| assert_includes job.fetch("steps").first.fetch("env").values.join(" "), "needs.#{needed}.result" }
      assert_equal job.fetch("needs").length, commands(aggregate).scan(/= success/).length
      env_names = job.fetch("steps").first.fetch("env").keys
      env_names.product(%w[failure cancelled skipped]).each do |changed, result|
        env = env_names.to_h { |name| [name, name == changed ? result : "success"] }
        _, status = Open3.capture2e(env, "bash", "-c", commands(aggregate))
        refute status.success?, "#{aggregate} accepted #{changed}=#{result}"
      end
      _, status = Open3.capture2e(env_names.to_h { |name| [name, "success"] }, "bash", "-c", commands(aggregate))
      assert status.success?, "#{aggregate} rejected all successful shards"
    end
    {
      "mac" => {
        "needs" => {"PR_NATIVE" => "mac_pr_native", "CORE" => "mac_core", "INTEGRATION" => "mac_integration"},
        "trusted" => {"PR_NATIVE" => "skipped", "CORE" => "success", "INTEGRATION" => "success"},
        "pull_request" => {"PR_NATIVE" => "success", "CORE" => "skipped", "INTEGRATION" => "skipped"},
      },
      "approval_storage_mac" => {
        "needs" => {"PR_NATIVE" => "mac_pr_native", "CORE" => "mac_core"},
        "trusted" => {"PR_NATIVE" => "skipped", "CORE" => "success"},
        "pull_request" => {"PR_NATIVE" => "success", "CORE" => "skipped"},
      },
    }.each do |aggregate, expected|
      job = @jobs.fetch(aggregate)
      assert_equal "${{ always() }}", job.fetch("if")
      trusted, pull_request, unsupported = job.fetch("steps")
      assert_equal trusted_mac_condition, trusted.fetch("if")
      assert_equal "github.event_name == 'pull_request'", pull_request.fetch("if")
      assert_equal "github.event_name != 'pull_request' && github.ref != 'refs/heads/main'", unsupported.fetch("if")
      assert_equal "exit 1", unsupported.fetch("run")
      assert_equal expected.fetch("needs").keys, trusted.fetch("env").keys
      assert_equal trusted.fetch("env"), pull_request.fetch("env")
      expected.fetch("needs").each do |name, need|
        assert_includes trusted.fetch("env").fetch(name), "needs.#{need}.result"
      end
      {trusted => expected.fetch("trusted"), pull_request => expected.fetch("pull_request")}.each do |step, accepted|
        _, status = Open3.capture2e(accepted, "bash", "-c", step.fetch("run"))
        assert status.success?, "#{aggregate} rejected #{accepted.inspect}"
        accepted.each do |changed, required|
          (%w[success failure cancelled skipped] - [required]).each do |result|
            rejected = accepted.merge(changed => result)
            _, status = Open3.capture2e(rejected, "bash", "-c", step.fetch("run"))
            refute status.success?, "#{aggregate} accepted #{rejected.inspect}"
          end
        end
      end
    end
  end
  def test_mac_checkout_removes_stale_source_but_preserves_only_root_cargo_cache
    %w[mac_core mac_integration].each do |shard|
      steps = @jobs.fetch(shard).fetch("steps")
      cleanup = steps.find { |step| step["name"] == "Clean source while retaining the Cargo build cache" }
      assert_equal "clean_source", cleanup.fetch("id")
      steps.select { |step| step.dig("with", "path")&.start_with?("target/") }.each do |upload|
        path = upload.fetch("with").fetch("path")
        expected = if path.start_with?("target/w4-acceptance/")
          "${{ always() && steps.clean_source.outcome == 'success' && hashFiles('target/w4-acceptance/macos/**') != '' }}"
        elsif path.start_with?("target/w5-acceptance/")
          "${{ always() && steps.clean_source.outcome == 'success' && hashFiles('target/w5-acceptance/macos/**') != '' }}"
        else
          "${{ always() && steps.clean_source.outcome == 'success' }}"
        end
        assert_equal expected, upload.fetch("if")
      end
      assert_operator steps.index(cleanup), :>, steps.index { |step| step["uses"] == "actions/checkout@v5" }
      assert_operator steps.index(cleanup), :<, steps.index { |step| step["name"] == "Node runtime" }
      Dir.mktmpdir("alloy-ci-checkout-") do |root|
        run = lambda do |*argv|
          output, status = Open3.capture2e(*argv, chdir: root)
          assert status.success?, output
          output.strip
        end
        run.call("git", "init", "-q")
        File.write(File.join(root, "tracked"), "candidate\n")
        File.write(File.join(root, ".gitignore"), "target/\nignored-source\n")
        run.call("git", "add", "tracked", ".gitignore")
        run.call("git", "-c", "user.name=CI Test", "-c", "user.email=ci@example.invalid", "-c", "commit.gpgsign=false", "commit", "-qm", "fixture")
        candidate = run.call("git", "rev-parse", "HEAD")
        File.write(File.join(root, "tracked"), "stale edit\n")
        File.write(File.join(root, "ignored-source"), "must remove")
        File.write(File.join(root, "untracked-source"), "must remove")
        %w[debug release].each do |profile|
          FileUtils.mkdir_p(File.join(root, "target", profile))
          File.write(File.join(root, "target", profile, "cache"), "compiled output")
        end
        FileUtils.mkdir_p(File.join(root, "stale", "target"))
        File.write(File.join(root, "stale", "target", "foreign"), "must remove")
        %w[w4-acceptance w5-acceptance phase-1-acceptance].each do |name|
          FileUtils.mkdir_p(File.join(root, "target", name))
          File.write(File.join(root, "target", name, "stale-proof"), "old candidate")
        end
        output, status = Open3.capture2e({"CI_CANDIDATE" => candidate}, "bash", "-c", cleanup.fetch("run"), chdir: root)
        assert status.success?, output
        assert_equal "candidate\n", File.read(File.join(root, "tracked"))
        %w[debug release].each do |profile|
          assert_equal "compiled output", File.read(File.join(root, "target", profile, "cache"))
        end
        %w[ignored-source untracked-source stale].each { |name| refute File.exist?(File.join(root, name)), name }
        %w[w4-acceptance w5-acceptance phase-1-acceptance].each do |name|
          refute File.exist?(File.join(root, "target", name)), name
        end
        assert_equal "", run.call("git", "status", "--porcelain=v1", "--untracked-files=all")
      end
    end
  end

end
