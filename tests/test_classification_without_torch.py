"""The public classification package also supports classical-only environments."""

import subprocess
import sys
import textwrap


def test_classical_backend_imports_first_without_torch():
    check = textwrap.dedent("""
        import sys
        class WithoutTorch:
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "torch" or fullname.startswith("torch."):
                    raise ModuleNotFoundError("No module named 'torch'", name=fullname)
                return None

        sys.meta_path.insert(0, WithoutTorch())
        from tabnetics.classification import SklearnBackend
        from tabnetics.pipeline import DFFSConfig
        backend = SklearnBackend(candidate_names=("lr",))
        assert backend.name() == "sklearn"
        assert DFFSConfig().model_candidates
        assert "torch" not in sys.modules
    """)
    subprocess.run([sys.executable, "-c", check], check=True)
