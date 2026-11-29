"""Keep GPU dependencies out of the CPU package's normal import path."""

import ast
from pathlib import Path

MODEL_PACKAGES = {"torch", "torchaudio", "transformers", "nemo", "qwen_asr"}
PACKAGE = Path(__file__).resolve().parents[1] / "src" / "qwen3_asr_diarization"


def main() -> None:
    errors = []
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        allowed = {
            child
            for function in tree.body
            if path == PACKAGE / "cli.py"
            and isinstance(function, ast.FunctionDef)
            and function.name == "_doctor"
            for guard in function.body
            if isinstance(guard, ast.If)
            and isinstance(guard.test, ast.Name)
            and guard.test.id == "check_gpu"
            for statement in guard.body
            for child in ast.walk(statement)
        }
        if path == PACKAGE / "model_runtime.py":
            allowed.update(
                statement
                for function in tree.body
                if isinstance(function, ast.FunctionDef)
                and function.name in {"load_qwen", "load_scicom", "load_nemo"}
                for statement in function.body
            )
        if (
            path.name
            in {
                "shared_head.py",
                "training.py",
                "runner.py",
                "feature_cache.py",
                "speaker_probe.py",
                "speaker_geometry.py",
                "head_diagnostics.py",
            }
            and path.parent == PACKAGE
        ):
            # This optional Torch leaf is loaded by the training/inference entry points only.
            allowed.update(tree.body)
            for function in tree.body:
                if isinstance(function, ast.FunctionDef) and function.name == "build_head":
                    allowed.update(function.body)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                modules = [node.module or ""]
            else:
                continue
            for module in modules:
                root = module.split(".")[0]
                if root in MODEL_PACKAGES and node not in allowed:
                    errors.append(
                        f"{path.name}:{node.lineno}: move {module} to an opt-in backend "
                        "and keep model imports behind its runtime entry point"
                    )
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
