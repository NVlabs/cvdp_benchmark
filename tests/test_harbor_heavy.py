# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic local Git repositories only; no datasets, Harbor, or Docker."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from src.adapters.harbor.heavy import materialize_repository, plan_repository
from src.config_manager import config


class HarborHeavyRepositoryTests(unittest.TestCase):
    def setUp(self):
        if not shutil.which("git", path=os.defpath):
            self.skipTest("git is required")
        temporary = tempfile.TemporaryDirectory(prefix="harbor-heavy-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.enterContext(patch.dict(config.config, {"CVDP_HEAVY_REPOS_PATH": None}))
        self.git_env = {
            "PATH": os.defpath,
            "HOME": str(self.root),
            "LC_ALL": "C",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_AUTHOR_NAME": "Synthetic",
            "GIT_AUTHOR_EMAIL": "test@example.invalid",
            "GIT_COMMITTER_NAME": "Synthetic",
            "GIT_COMMITTER_EMAIL": "test@example.invalid",
        }

    def git(self, repo, *args, check=True):
        return subprocess.run(
            ["git", "-C", str(repo), *map(str, args)],
            env=self.git_env,
            capture_output=True,
            text=True,
            check=check,
        )

    def repository(self, name="upstream", *, sha256=False):
        repo = self.root / name
        repo.mkdir(parents=True)
        args = ["init", "--template="]
        if sha256:
            args += ["--object-format=sha256"]
        result = self.git(repo, *args, check=not sha256)
        if result.returncode:
            self.skipTest("this Git does not support SHA-256 repositories")
        return repo

    def write(self, repo, name, text):
        target = repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        return target

    def commit(self, repo, text="synthetic change"):
        self.git(repo, "add", "--all")
        self.git(repo, "commit", "-m", text)
        return self.git(repo, "rev-parse", "HEAD").stdout.strip()

    def bundle(self, repo, name=None):
        target = self.root / (name or (repo.name + ".bundle"))
        self.git(repo, "bundle", "create", target, "--all")
        return target

    def context(self, repo, commit):
        return {
            "repo": str(repo),
            "commit": commit,
            "patch": {"src/design.sv": "REFERENCE_ANSWER_SENTINEL"},
            "output": "REFERENCE_OUTPUT_SENTINEL",
        }

    def snapshot(self, root):
        return {
            str(path.relative_to(root)): ("link", os.readlink(path))
            if path.is_symlink()
            else ("file", hashlib.sha256(path.read_bytes()).hexdigest())
            for path in root.rglob("*")
            if path.is_symlink() or path.is_file()
        }

    def export(self, source, commit, name="workspace"):
        plan = plan_repository(self.context(source, commit))
        target = self.root / name
        provenance = materialize_repository(plan, target)
        self.assertEqual(plan, provenance)
        json.dumps(provenance)
        return target, provenance

    def test_wrapper_exports_only_external_and_merged_public_docs(self):
        repo = self.repository("cvdp_wrapper")
        self.write(repo, "external/rtl/design.sv", "unmodified starter\n")
        self.write(repo, "external/docs/tool.md", "upstream docs")
        self.write(repo, "external/docs/same.md", "same docs")
        self.write(repo, "docs/same.md", "same docs")
        self.write(repo, "docs/task.md", "task docs")
        self.write(repo, "src/check.py", "HIDDEN_HARNESS_SENTINEL")
        self.write(repo, "patches/answer.patch", "HIDDEN_REFERENCE_SENTINEL")
        commit = self.commit(repo)
        before = self.snapshot(repo)
        target, provenance = self.export(repo, commit)
        self.assertEqual(provenance["root_dir"], "external")
        self.assertEqual(provenance["workspace_kind"], "wrapper_external_plus_docs")
        self.assertEqual(
            sorted(self.snapshot(target)),
            ["docs/same.md", "docs/task.md", "docs/tool.md", "rtl/design.sv"],
        )
        self.assertEqual((target / "rtl/design.sv").read_text(), "unmodified starter\n")
        self.assertEqual(self.snapshot(repo), before)

    def test_full_root_bundle_is_exact_shallow_commit_without_other_refs_or_history(
        self,
    ):
        repo = self.repository("cvdp_ext_upstream")
        self.write(repo, "history-only.txt", "OLD_HISTORY_SENTINEL")
        ancestor = self.commit(repo)
        (repo / "history-only.txt").unlink()
        self.write(repo, "src/design.sv", "public source\n")
        self.write(repo, "README.md", "public readme\n")
        wanted = self.commit(repo)
        self.git(repo, "tag", "requested-tag", wanted)
        self.write(repo, "future.txt", "FUTURE_HISTORY_SENTINEL")
        future = self.commit(repo)
        bundle = self.bundle(repo)
        before, bundle_before = self.snapshot(repo), bundle.read_bytes()
        target, provenance = self.export(bundle, wanted)
        self.assertIsNone(provenance["root_dir"])
        self.assertEqual(provenance["source_kind"], "bundle")
        self.assertEqual(
            provenance["source_sha256"], hashlib.sha256(bundle_before).hexdigest()
        )
        self.assertEqual((target / "src/design.sv").read_text(), "public source\n")
        self.assertFalse((target / "future.txt").exists())
        self.assertEqual(self.git(target, "rev-parse", "HEAD").stdout.strip(), wanted)
        self.assertEqual(
            self.git(target, "rev-parse", "--is-shallow-repository").stdout.strip(),
            "true",
        )
        self.assertEqual(
            self.git(target, "rev-list", "--all").stdout.splitlines(), [wanted]
        )
        self.assertEqual(self.git(target, "for-each-ref").stdout, "")
        for unavailable in (ancestor, future):
            self.assertNotEqual(
                self.git(target, "cat-file", "-e", unavailable, check=False).returncode,
                0,
            )
        self.assertEqual(self.git(target, "remote").stdout, "")
        self.assertEqual(self.git(target, "status", "--porcelain").stdout, "")
        self.assertFalse((target / ".git/objects/info/alternates").exists())
        self.assertFalse((target / ".git/hooks").exists())
        self.assertTrue(
            all(
                path.stat().st_nlink == 1
                for path in (target / ".git/objects").rglob("*")
                if path.is_file()
            )
        )
        self.assertEqual(self.snapshot(repo), before)
        self.assertEqual(bundle.read_bytes(), bundle_before)

    def test_directory_checkout_ignores_dirty_files_and_source_local_hooks_filters(
        self,
    ):
        repo = self.repository()
        self.write(repo, ".gitattributes", "*.txt filter=hostile\n")
        self.write(repo, "public.txt", "committed\n")
        wanted = self.commit(repo)
        self.write(repo, "public.txt", "dirty working tree\n")
        self.write(repo, "untracked.txt", "do not export")
        marker = self.root / "executed"
        command = f"touch '{marker}'"
        self.git(repo, "config", "filter.hostile.smudge", command)
        hooks = repo / ".git/hooks"
        hooks.mkdir()
        hook = self.write(
            repo, ".git/hooks/post-checkout", "#!/bin/sh\n" + command + "\n"
        )
        hook.chmod(0o755)
        self.git(repo, "config", "uploadpack.packObjectsHook", command)
        before = self.snapshot(repo)
        target, _ = self.export(repo, wanted)
        self.assertEqual((target / "public.txt").read_text(), "committed\n")
        self.assertFalse((target / "untracked.txt").exists())
        self.assertFalse(marker.exists())
        self.assertNotIn("hostile", (target / ".git/config").read_text())
        self.assertEqual(self.snapshot(repo), before)

    def test_host_git_environment_global_config_and_templates_are_not_inherited(self):
        repo = self.repository()
        self.write(repo, ".gitattributes", "*.txt filter=hostile\n")
        self.write(repo, "public.txt", "LF only\n")
        wanted = self.commit(repo)
        marker = self.root / "executed"
        hooks = self.root / "host-hooks"
        hooks.mkdir()
        hook = hooks / "post-checkout"
        hook.write_text(f"#!/bin/sh\ntouch '{marker}'\n")
        hook.chmod(0o755)
        template = self.root / "host-template"
        (template / "hooks").mkdir(parents=True)
        shutil.copy2(hook, template / "hooks/post-checkout")
        global_config = self.root / ".gitconfig"
        global_config.write_text(
            f"[core]\n hooksPath = {hooks}\n autocrlf = true\n[filter \"hostile\"]\n smudge = touch '{marker}'\n required = true\n"
        )
        hostile = {
            "HOME": str(self.root),
            "GIT_CONFIG_GLOBAL": str(global_config),
            "GIT_CONFIG_SYSTEM": str(global_config),
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "core.hooksPath",
            "GIT_CONFIG_VALUE_0": str(hooks),
            "GIT_TEMPLATE_DIR": str(template),
            "GIT_DIR": "/does-not-exist",
            "GIT_WORK_TREE": "/does-not-exist",
            "GIT_OBJECT_DIRECTORY": "/does-not-exist",
            "GIT_ALTERNATE_OBJECT_DIRECTORIES": "/does-not-exist",
            "GIT_CONFIG_PARAMETERS": "invalid injected config",
            "GIT_SSH_COMMAND": "false",
        }
        with patch.dict(os.environ, hostile):
            target, _ = self.export(repo, wanted)
        self.assertEqual((target / "public.txt").read_bytes(), b"LF only\n")
        self.assertFalse(marker.exists())
        self.assertFalse((target / ".git/hooks").exists())

    def test_native_resolution_linked_bundle_and_path_based_root_heuristic(self):
        repo = self.repository("source")
        self.write(repo, "external/file.txt", "public")
        commit = self.commit(repo)
        bundle = self.bundle(repo)
        configured = self.root / "cvdp_collection"
        configured.mkdir()
        linked = configured / "ordinary.bundle"
        linked.symlink_to(Path("..") / bundle.name)
        with patch.dict(config.config, {"CVDP_HEAVY_REPOS_PATH": str(configured)}):
            plan = plan_repository({"repo": "ordinary", "commit": commit})
        self.assertEqual(plan["resolved_source"], str(linked))
        self.assertEqual(plan["source_path"], str(bundle))
        self.assertEqual(plan["root_dir"], "external")
        destination = self.root / "linked-export"
        materialize_repository(plan, destination)
        self.assertEqual((destination / "file.txt").read_text(), "public")

    def test_missing_remote_nonbundle_and_invalid_commits_fail_closed(self):
        repo = self.repository()
        self.write(repo, "public", "data")
        commit = self.commit(repo)
        invalid = [None, "HEAD", commit[:12], "-" * 40, "a" * 41, "a" * 40]
        for bad in invalid:
            with self.subTest(commit=bad), self.assertRaises(ValueError):
                plan_repository({"repo": str(repo), "commit": bad})
        nonbundle = self.root / "not-a-bundle"
        nonbundle.write_text("not git")
        sources = [
            "https://example.invalid/repo.git",
            "git@example.invalid:repo",
            "file:///tmp/repo",
            "ext::anything",
            str(self.root / "missing"),
            str(nonbundle),
        ]
        for source in sources:
            with self.subTest(source=source), self.assertRaises(ValueError):
                plan_repository({"repo": source, "commit": commit})

    def test_commit_must_not_be_an_annotated_tag_object(self):
        repo = self.repository()
        self.write(repo, "public", "data")
        self.commit(repo)
        self.git(repo, "tag", "-a", "tag", "-m", "synthetic tag")
        tag = self.git(repo, "rev-parse", "tag").stdout.strip()
        with self.assertRaisesRegex(ValueError, "does not identify a commit"):
            plan_repository({"repo": str(repo), "commit": tag})

    def test_sha256_repository_commit(self):
        repo = self.repository(sha256=True)
        self.write(repo, "public", "data")
        commit = self.commit(repo)
        self.assertEqual(len(commit), 64)
        target, plan = self.export(self.bundle(repo), commit)
        self.assertEqual(self.git(target, "rev-parse", "HEAD").stdout.strip(), commit)
        self.assertEqual(len(plan["tree"]), 64)

    def test_docs_conflicts_and_symlink_ancestors_are_rejected_during_planning(self):
        for variant in (
            "different-file",
            "file-directory",
            "ancestor-symlink",
            "docs-symlink",
        ):
            with self.subTest(variant=variant):
                repo = self.repository("cvdp_" + variant)
                self.write(repo, "external/public", "data")
                self.write(repo, "docs/guide/info", "public docs")
                if variant == "different-file":
                    self.write(repo, "external/docs/guide/info", "conflicting docs")
                elif variant == "file-directory":
                    self.write(repo, "external/docs/guide", "file instead of directory")
                elif variant == "ancestor-symlink":
                    self.write(repo, "external/elsewhere/info", "public docs")
                    (repo / "external/docs").mkdir()
                    (repo / "external/docs/guide").symlink_to("../elsewhere")
                else:
                    (repo / "docs/link").symlink_to("guide/info")
                commit = self.commit(repo)
                with self.assertRaises(ValueError):
                    plan_repository(self.context(repo, commit))

    def test_escaping_absolute_cyclic_and_relocation_symlinks_are_rejected(self):
        for variant, link in (
            ("escape", "../hidden"),
            ("absolute", "/etc/passwd"),
            ("cycle", "link"),
            ("relocation", "../external/public"),
        ):
            with self.subTest(variant=variant):
                repo = self.repository("cvdp_" + variant)
                self.write(repo, "external/public", "data")
                self.write(repo, "hidden", "hidden wrapper sentinel")
                (repo / "external/link").symlink_to(link)
                commit = self.commit(repo)
                with self.assertRaisesRegex(ValueError, "symlink"):
                    plan_repository(self.context(repo, commit))

    def test_safe_relative_symlinks_and_executable_mode_are_preserved(self):
        repo = self.repository("cvdp_wrapper")
        script = self.write(repo, "external/bin/run", "#!/bin/sh\nexit 0\n")
        script.chmod(0o755)
        (repo / "external/run").symlink_to("bin/run")
        commit = self.commit(repo)
        target, _ = self.export(repo, commit)
        self.assertEqual(os.readlink(target / "run"), "bin/run")
        self.assertEqual((target / "run").read_text(), script.read_text())
        self.assertTrue((target / "bin/run").stat().st_mode & 0o111)

    def test_gitlinks_and_alternate_object_stores_are_rejected(self):
        repo = self.repository()
        self.write(repo, "public", "data")
        initial = self.commit(repo)
        self.git(
            repo, "update-index", "--add", "--cacheinfo", f"160000,{initial},submodule"
        )
        self.git(repo, "commit", "-m", "synthetic gitlink")
        commit = self.git(repo, "rev-parse", "HEAD").stdout.strip()
        with self.assertRaisesRegex(ValueError, "gitlinks"):
            plan_repository(self.context(repo, commit))
        (repo / ".git/objects/info/alternates").write_text("/unrelated/object/store\n")
        with self.assertRaisesRegex(ValueError, "alternate object stores"):
            plan_repository(self.context(repo, initial))

    def test_changed_bundle_or_plan_and_existing_destination_are_rejected_without_writes(
        self,
    ):
        repo = self.repository()
        self.write(repo, "public", "data")
        commit = self.commit(repo)
        bundle = self.bundle(repo)
        plan = plan_repository(self.context(bundle, commit))
        destination = self.root / "output"
        with self.assertRaisesRegex(ValueError, "provenance changed"):
            materialize_repository({**plan, "tree": "0" * 40}, destination)
        self.assertFalse(destination.exists())
        self.assertFalse(list(self.root.glob("harbor-heavy-*")))
        destination.mkdir()
        sentinel = self.write(destination, "keep", "existing user content")
        with self.assertRaisesRegex(ValueError, "fresh"):
            materialize_repository(plan, destination)
        self.assertEqual(sentinel.read_text(), "existing user content")
        bundle.write_bytes(bundle.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "source changed"):
            materialize_repository(plan, self.root / "changed-output")
        self.assertFalse((self.root / "changed-output").exists())

    def test_destination_inside_source_is_rejected(self):
        repo = self.repository()
        self.write(repo, "public", "data")
        plan = plan_repository(self.context(repo, self.commit(repo)))
        with self.assertRaisesRegex(ValueError, "inside its source"):
            materialize_repository(plan, repo / "export")
        self.assertFalse((repo / "export").exists())

    def test_copy_failure_cleans_staging_without_a_partial_destination(self):
        repo = self.repository()
        self.write(repo, "public", "data")
        plan = plan_repository(self.context(repo, self.commit(repo)))
        destination = self.root / "failed-export"

        def fail_after_partial_copy(source, target, **kwargs):
            Path(target).mkdir()
            (Path(target) / "partial").write_text("incomplete staging")
            raise OSError("synthetic copy failure")

        with patch(
            "src.adapters.harbor.heavy.shutil.copytree",
            side_effect=fail_after_partial_copy,
        ):
            with self.assertRaisesRegex(ValueError, "materialization failed"):
                materialize_repository(plan, destination)
        self.assertFalse(destination.exists())
        self.assertFalse(list(self.root.glob("harbor-heavy-*")))

    def test_reference_fields_are_never_accessed(self):
        repo = self.repository()
        self.write(repo, "public", "unmodified source")
        commit = self.commit(repo)

        class PublicContextOnly(dict):
            def get(self, key, default=None):
                if key not in ("repo", "commit"):
                    raise AssertionError("Reference fields must not be inspected")
                return super().get(key, default)

        context = PublicContextOnly(self.context(repo, commit))
        plan = plan_repository(context)
        target = self.root / "public-export"
        materialize_repository(plan, target)
        self.assertEqual((target / "public").read_text(), "unmodified source")
        self.assertEqual(
            sorted(path.name for path in target.iterdir()), [".git", "public"]
        )

    def test_materialized_git_remains_usable_after_local_source_removal(self):
        repo = self.repository()
        self.write(repo, "public", "self-contained source")
        commit = self.commit(repo)
        bundle = self.bundle(repo)
        target, provenance = self.export(bundle, commit)
        shutil.rmtree(repo)
        bundle.unlink()
        self.assertEqual(self.git(target, "rev-parse", "HEAD").stdout.strip(), commit)
        self.assertEqual(self.git(target, "status", "--porcelain").stdout, "")
        self.assertEqual(
            self.git(target, "show", "HEAD:public").stdout, "self-contained source"
        )
        self.assertEqual(provenance["commit"], commit)


if __name__ == "__main__":
    unittest.main()
